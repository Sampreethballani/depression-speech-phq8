"""Inference on new recordings using the saved model bundle.

The bundle carries the exact audio and feature configuration used during
training, so a new recording is processed identically to the training data.
"""

from __future__ import annotations

import json
import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd

from . import tone as tone_module
from .audio import AudioValidationError, preprocess_audio, probe_duration_sec
from .config import load_config, resolve_path
from .features import extract_features

# PHQ-8 severity bands (Kroenke et al., 2009 - the instrument's own bands)
SEVERITY_BANDS = (
    (0, 4, "Minimal"),
    (5, 9, "Mild"),
    (10, 14, "Moderate"),
    (15, 19, "Moderately severe"),
    (20, 24, "Severe"),
)


# Duration policy (see artifacts/reports/duration_sensitivity.json).
# The saved model was trained on full interviews: the shortest training
# recording is 164 s, the median is 841 s. Count-type features (pause count)
# scale with duration, and the rate/speech-ratio measures keep drifting until
# roughly five minutes. A clip shorter than the shortest training recording is
# therefore outside the model's range, so it is refused instead of scored.
MIN_ANALYSIS_SECONDS = 180.0
SHORT_RECORDING_SECONDS = 300.0

# Longest upload that is analysed. A 20-minute interview needs about 1.1 GB
# of memory, which the free Render plan (512 MB) cannot serve, so the limit is
# configurable per deployment: render.yaml sets 240 s there. The default keeps
# a developer machine able to score longer recordings.
MAX_AUDIO_SECONDS_ENV = "MAX_AUDIO_SECONDS"
DEFAULT_MAX_AUDIO_SECONDS = 300.0


def max_audio_seconds() -> float:
    """Longest accepted recording in seconds, read from the environment."""
    raw = os.environ.get(MAX_AUDIO_SECONDS_ENV, "").strip()
    if not raw:
        return DEFAULT_MAX_AUDIO_SECONDS
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_MAX_AUDIO_SECONDS
    if not math.isfinite(value) or value <= 0:
        return DEFAULT_MAX_AUDIO_SECONDS
    return value


def _too_long_message(duration: float, limit: float) -> str:
    return (
        f"Recording longer than the limit: {duration:.0f} s > {limit:.0f} s. "
        f"The limit is set by the {MAX_AUDIO_SECONDS_ENV} setting. Use a "
        "shorter clip (a few minutes of speech is enough), or raise the "
        "setting on a larger server plan."
    )


class ModelNotFoundError(FileNotFoundError):
    """Raised when no trained model bundle exists yet."""


def default_bundle_path() -> Path:
    return resolve_path(load_config()["model_path"])


def severity_band(score: float) -> dict:
    """Map a (possibly clipped) PHQ-8 estimate to its severity band."""
    score = float(np.clip(score, 0, 24))
    # Half-open intervals: a continuous estimate such as 9.13 belongs to the
    # 5-9 band, not to a gap between two integer-valued bands.
    for lo, hi, label in SEVERITY_BANDS:
        if lo <= score < hi + 1:
            return {"label": label, "range": f"{lo}-{hi}", "low": lo, "high": hi}
    return {"label": "Severe", "range": "20-24", "low": 20, "high": 24}


@lru_cache(maxsize=1)
def load_tone_reference() -> Optional[dict]:
    """Load the vocal-tone reference percentiles, if they were built.

    Written by ``scripts/build_tone_reference.py``. Missing file is not an
    error: the tone block then shows measurements without comparative wording.
    """
    cfg = load_config()
    path = resolve_path(cfg["reports_dir"]) / "tone_reference.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return None


def load_bundle(path: Optional[str | Path] = None) -> dict:
    """Load the trained model bundle (joblib) and sanity-check it."""
    bundle_path = Path(path) if path else default_bundle_path()
    if not bundle_path.exists():
        raise ModelNotFoundError(
            f"Trained model not found at '{bundle_path}'.\n"
            "Train it first:\n"
            "    python -m depression_speech train\n"
            "(requires the DAIC-WOZ dataset under the configured data root)."
        )
    bundle = joblib.load(bundle_path)
    for key in ("pipeline", "feature_names", "feature_config", "audio_config",
                "target", "metrics"):
        if key not in bundle:
            raise ModelNotFoundError(
                f"Model bundle '{bundle_path}' is incomplete (missing '{key}'). "
                "Retrain with: python -m depression_speech train"
            )
    return bundle


def predict_audio(path: str | Path, bundle: Optional[dict] = None,
                  min_duration_sec: float = MIN_ANALYSIS_SECONDS,
                  max_duration_sec: Optional[float] = None) -> dict:
    """Run the full prediction pipeline on one audio file.

    Raises AudioValidationError with a user-facing message for invalid
    input (missing, corrupt, silent, too short). The upload is only read; it
    is never copied, logged or stored by this function.
    """
    # Length check first, from the file header only: a long upload is refused
    # before the audio is decoded, so the server never spends the memory.
    limit = (float(max_duration_sec) if max_duration_sec is not None
             else max_audio_seconds())
    probed = probe_duration_sec(path)
    if probed is not None and probed > limit:
        raise AudioValidationError(_too_long_message(probed, limit))

    if bundle is None:
        bundle = load_bundle()

    y, sr, duration = preprocess_audio(path, bundle["audio_config"])
    # Second check for formats whose header does not state the length.
    if duration > limit:
        raise AudioValidationError(_too_long_message(duration, limit))
    if duration < float(min_duration_sec):
        raise AudioValidationError(
            f"Recording too short to score: {duration:.0f} s. The model was "
            f"trained on interview-length recordings (164-1782 s, median "
            f"841 s), and pause counts grow with recording length. Use a clip "
            f"of at least {float(min_duration_sec):.0f} s, ideally 5 minutes "
            f"or more."
        )
    feats = extract_features(y, sr, bundle["feature_config"])
    missing = [name for name in bundle["feature_names"] if name not in feats]
    if missing:
        raise RuntimeError(
            f"Extracted features do not match the model bundle: {len(missing)} "
            f"missing (e.g. {missing[:3]}). The bundle was built with a "
            "different feature configuration."
        )
    row = pd.DataFrame([dict(feats)]).reindex(columns=bundle["feature_names"])

    raw = float(np.asarray(bundle["pipeline"].predict(row))[0])
    lo, hi = bundle["target"]["min"], bundle["target"]["max"]
    score = float(np.clip(raw, lo, hi))
    band = severity_band(score)

    holdout = bundle["metrics"].get("holdout_regression", {}) or {}
    reference = load_tone_reference()
    tone_block = tone_module.analyse(dict(feats), duration, reference)
    short = bool(duration < SHORT_RECORDING_SECONDS)
    return {
        "phq8_estimate": round(score, 2),
        "raw_estimate": round(raw, 2),
        "clipped": bool(raw < lo or raw > hi),
        "band": band,
        "above_screening_threshold": bool(
            score >= bundle["target"]["binary_threshold"]),
        "screening_threshold": int(bundle["target"]["binary_threshold"]),
        "typical_error_mae": holdout.get("mae"),
        "typical_error_n": holdout.get("n"),
        "duration_sec": round(float(duration), 2),
        "short_recording": short,
        "short_recording_note": (
            f"This recording is {duration:.0f} s. Training recordings were "
            "mostly 5-30 minutes, so a short clip is scored outside the range "
            "the model was fitted on. Treat the number as indicative only."
            if short else None
        ),
        "n_features": len(bundle["feature_names"]),
        "model_name": bundle["metrics"].get("best_model"),
        "audio_file": str(path),
        "tone": tone_block,
        "tone_summary": tone_module.summarise(tone_block["rows"]),
    }


def bundle_summary(bundle: dict) -> dict:
    """Compact, JSON-serialisable description of a bundle (for the app)."""
    return {
        "model_name": bundle["metrics"].get("best_model"),
        "trained_at": bundle.get("trained_at"),
        "dataset": bundle.get("dataset"),
        "split_mode": bundle.get("split_mode"),
        "metrics": bundle.get("metrics"),
        "importance": bundle.get("importance", [])[:15],
        "target": bundle.get("target"),
        "disclaimer": bundle.get("disclaimer"),
        "library_versions": bundle.get("library_versions"),
    }


def write_summary(path: str | Path, bundle: dict) -> None:
    Path(path).write_text(json.dumps(bundle_summary(bundle), indent=2, default=str),
                          encoding="utf-8")
