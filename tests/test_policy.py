"""Behavioural policy tests: bands, duration, bundle contract, honesty.

These tests use the real (committed) model bundle and synthetic audio only.
No research audio and no real participant scores are used.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

from depression_speech.audio import AudioValidationError
from depression_speech.config import PROJECT_ROOT
from depression_speech.features import expected_feature_names
from depression_speech.predict import (DEFAULT_MAX_AUDIO_SECONDS,
                                       MIN_ANALYSIS_SECONDS, ModelNotFoundError,
                                       load_bundle, max_audio_seconds,
                                       predict_audio, severity_band)
from depression_speech.tone import table_rows

from conftest import make_wav, speech_like


@pytest.fixture(scope="module")
def bundle():
    return load_bundle()


@pytest.fixture(scope="module")
def long_wav(tmp_path_factory) -> Path:
    """200 s synthetic clip: above the analysis minimum, cheap to extract."""
    path = tmp_path_factory.mktemp("long") / "long.wav"
    return make_wav(path, speech_like(dur=200.0, f0=140.0, seed=7))


# --------------------------------------------------------------------------- #
# Severity bands (I-12: half-open intervals)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("score,expected", [
    (0.0, "Minimal"),
    (4.0, "Minimal"),
    (4.9, "Minimal"),
    (4.999, "Minimal"),
    (5.0, "Mild"),
    (9.13, "Mild"),
    (9.99, "Mild"),
    (10.0, "Moderate"),
    (14.99, "Moderate"),
    (15.0, "Moderately severe"),
    (19.99, "Moderately severe"),
    (20.0, "Severe"),
    (24.0, "Severe"),
])
def test_band_boundaries(score, expected):
    assert severity_band(score)["label"] == expected


@pytest.mark.parametrize("score,expected", [
    (-5.0, "Minimal"),
    (0.0, "Minimal"),
    (24.0, "Severe"),
    (31.0, "Severe"),
])
def test_out_of_range_scores_are_clipped_to_a_band(score, expected):
    band = severity_band(score)
    assert band["label"] == expected
    assert 0 <= band["low"] <= band["high"] <= 24


# --------------------------------------------------------------------------- #
# Bundle contract
# --------------------------------------------------------------------------- #
def test_bundle_feature_names_match_the_extractor(bundle):
    expected = expected_feature_names(
        int(bundle["audio_config"]["sample_rate"]), bundle["feature_config"])
    assert bundle["feature_names"] == expected
    assert len(bundle["feature_names"]) == 209


def test_bundle_contains_no_audio_and_no_participant_scores(bundle):
    """The deployable bundle must hold statistics and weights only."""
    blob = Path(PROJECT_ROOT / "artifacts/model_bundle.joblib").read_bytes()
    assert b"RIFF" not in blob and b"WAVE" not in blob
    assert "raw_audio" not in bundle and "transcripts" not in bundle
    assert "holdout_participant_ids" not in bundle
    # No per-participant prediction table is stored.
    assert "predictions" not in bundle
    # No key may name a participant list, an ID column or an audio path.
    for key in bundle:
        low = str(key).lower()
        assert "participant" not in low and "audio_path" not in low, key


def test_missing_bundle_raises_actionable_error(tmp_path):
    with pytest.raises(ModelNotFoundError, match="depression_speech train"):
        load_bundle(tmp_path / "missing.joblib")


# --------------------------------------------------------------------------- #
# Duration policy (I-4)
# --------------------------------------------------------------------------- #
def test_short_recording_is_refused_with_a_clear_message(bundle):
    with tempfile.TemporaryDirectory() as d:
        path = make_wav(Path(d) / "short.wav", speech_like(dur=10.0, seed=2))
        with pytest.raises(AudioValidationError, match="too short to score"):
            predict_audio(path, bundle=bundle)


def test_default_max_audio_seconds_is_300(monkeypatch):
    monkeypatch.delenv("MAX_AUDIO_SECONDS", raising=False)
    assert DEFAULT_MAX_AUDIO_SECONDS == 300.0
    assert max_audio_seconds() == 300.0


def test_max_audio_seconds_reads_the_environment(monkeypatch):
    monkeypatch.setenv("MAX_AUDIO_SECONDS", "240")
    assert max_audio_seconds() == 240.0
    monkeypatch.setenv("MAX_AUDIO_SECONDS", "not a number")
    assert max_audio_seconds() == DEFAULT_MAX_AUDIO_SECONDS


def test_too_long_recording_is_rejected_before_processing(monkeypatch, tmp_path):
    """A clip over MAX_AUDIO_SECONDS is refused from the header alone.

    No bundle is passed: the refusal must come before the model or the audio
    decoder is touched.
    """
    monkeypatch.setenv("MAX_AUDIO_SECONDS", "20")
    path = make_wav(tmp_path / "longer.wav", speech_like(dur=40.0, seed=3))
    with pytest.raises(AudioValidationError, match="longer than the limit"):
        predict_audio(path)


def test_recording_within_max_audio_seconds_is_scored(bundle, long_wav):
    # 200 s clip under the 300 s default: not refused.
    result = predict_audio(long_wav, bundle=bundle)
    assert result["duration_sec"] > MIN_ANALYSIS_SECONDS


def test_analysis_minimum_is_above_the_shortest_training_recording():
    # Shortest real training recording is 164 s (see
    # artifacts/reports/duration_sensitivity.json).
    assert MIN_ANALYSIS_SECONDS >= 164.0


def test_low_volume_recording_is_rejected(bundle, tmp_path):
    import soundfile as sf
    # Written without peak normalisation, unlike make_wav().
    y = (speech_like(dur=200.0, seed=5) * 1e-4).astype("float32")
    path = tmp_path / "quiet.wav"
    sf.write(path, y, 16000, subtype="PCM_16")
    with pytest.raises(AudioValidationError, match="silent"):
        predict_audio(path, bundle=bundle)


def test_silent_and_corrupt_uploads_fail_cleanly(bundle, tmp_path):
    silent = make_wav(tmp_path / "s.wav", np.zeros(200 * 16000, dtype=np.float32))
    with pytest.raises(AudioValidationError, match="silent"):
        predict_audio(silent, bundle=bundle)
    corrupt = tmp_path / "c.wav"
    corrupt.write_bytes(b"not audio" * 100)
    with pytest.raises(AudioValidationError):
        predict_audio(corrupt, bundle=bundle)


# --------------------------------------------------------------------------- #
# Prediction path, privacy and the rendered table
# --------------------------------------------------------------------------- #
def test_prediction_result_has_no_mood_or_emotion_label(bundle, long_wav):
    result = predict_audio(long_wav, bundle=bundle)
    assert set(result) >= {"phq8_estimate", "band", "duration_sec", "tone",
                           "above_screening_threshold", "typical_error_mae"}
    # No mood label or mood field anywhere in the result. The word may still
    # appear in explanatory prose such as "not a measure of emotion or mood".
    assert not [k for k in result if "mood" in k.lower()]
    assert not [k for k in result["tone"] if "mood" in k.lower()]
    assert result["tone"]["emotion"]["available"] is False


def test_prediction_does_not_store_the_upload(bundle, long_wav):
    """predict_audio reads the file and leaves no copy behind."""
    before = set(Path(tempfile.gettempdir()).glob("*"))
    predict_audio(long_wav, bundle=bundle)
    after = set(Path(tempfile.gettempdir()).glob("*"))
    assert after - before == set()


def test_plain_english_column_is_rendered_from_a_real_prediction(bundle, long_wav):
    result = predict_audio(long_wav, bundle=bundle)
    rows = table_rows(result["tone"])
    assert rows, "tone table must not be empty"
    assert set(rows[0]) == {"Measure", "Value", "Plain English", "Comparison"}
    filled = [r for r in rows if r["Plain English"] not in ("", "—")]
    assert len(filled) >= 10
    for row in rows:
        assert "mood" not in row["Plain English"].lower()
        assert "depress" not in row["Plain English"].lower()


def test_tone_block_survives_a_missing_reference(monkeypatch, bundle, long_wav):
    import depression_speech.predict as predict_module
    monkeypatch.setattr(predict_module, "load_tone_reference", lambda: None)
    result = predict_audio(long_wav, bundle=bundle)
    assert result["tone"]["reference_n"] is None
    assert table_rows(result["tone"])


def test_tone_block_uses_a_reference_when_present(monkeypatch, bundle, long_wav):
    import depression_speech.predict as predict_module
    ref = {
        "n": 57,
        "corpus": "daic_woz",
        "percentiles": {
            "vad_speech_ratio": {"n": 57, "p25": 0.05, "p50": 0.2, "p75": 0.5},
        },
    }
    monkeypatch.setattr(predict_module, "load_tone_reference", lambda: ref)
    result = predict_audio(long_wav, bundle=bundle)
    assert result["tone"]["reference_n"] == 57


# --------------------------------------------------------------------------- #
# Canonical metrics file and split integrity
# --------------------------------------------------------------------------- #
def _feature_cache_table():
    """The local feature cache, if it exists (it is not committed)."""
    import pandas as pd
    folder = PROJECT_ROOT / "artifacts/feature_cache"
    paths = sorted(folder.glob("features_*.csv")) if folder.is_dir() else []
    if not paths:
        return None
    return pd.read_csv(paths[-1])


def test_committed_metrics_contain_no_participant_ids_or_hashes():
    path = PROJECT_ROOT / "artifacts/reports/metrics.json"
    if not path.exists():
        pytest.skip("metrics.json not built")
    data = json.loads(path.read_text(encoding="utf-8"))
    run = data["canonical_run"]
    assert "participant_id_hashes" not in run
    assert not [k for k in run if "participant_id" in k]
    # Counts only: no per-participant rows anywhere in the canonical run.
    assert isinstance(run["n_train_participants"], int)
    assert isinstance(run["n_holdout_participants"], int)


def test_train_and_holdout_participants_are_disjoint():
    """Participant overlap check, hashed here at test time.

    The hashes are computed from the local feature cache, so no participant
    ID or ID hash is written to a committed file.
    """
    table = _feature_cache_table()
    if table is None:
        pytest.skip("feature cache not present (not committed)")
    path = PROJECT_ROOT / "artifacts/reports/metrics.json"
    if not path.exists():
        pytest.skip("metrics.json not built")
    data = json.loads(path.read_text(encoding="utf-8"))
    run = data["canonical_run"]

    train = set(table.loc[table["split"] == "train", "participant_id"])
    holdout = set(table.loc[table["split"] == "dev", "participant_id"])
    assert train and holdout
    assert train.isdisjoint(holdout)
    assert len(train) == run["n_train_participants"]
    assert len(holdout) == run["n_holdout_participants"]

    digest = {name: hashlib.sha256(
        ",".join(str(p) for p in sorted(ids)).encode()).hexdigest()
        for name, ids in (("train", train), ("holdout", holdout))}
    assert digest["train"] != digest["holdout"]
    assert run["n_train"] + run["n_holdout"] == run["n_labeled"]
    assert run["holdout"]["n"] == data["metrics"]["holdout_regression"]["n"]


def test_overlapping_partitions_are_rejected():
    import pandas as pd
    from depression_speech.splitting import LeakageError, leakage_report
    df = pd.DataFrame({"participant_id": [1, 2, 2, 3],
                       "phq8_score": [4.0, 5.0, 6.0, 7.0],
                       "split": ["train"] * 4})
    with pytest.raises(LeakageError, match="overlap"):
        leakage_report(df, {"train": np.array([0, 1]),
                            "dev": np.array([2]),
                            "test": np.array([3])}, "broken")


# ---------------------------------------------------------------------------
# Packaging: a source file that git ignores never reaches the deploy host.
# depression_speech/tone.py was ignored by a scratch-file pattern ("tone.py"
# with no leading slash), so the Render build imported a package without it
# and failed with "cannot import name 'tone'".
# ---------------------------------------------------------------------------

def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=PROJECT_ROOT,
                          capture_output=True, text=True, check=False)


def test_every_source_module_is_tracked_by_git():
    probe = _git("ls-files", "--error-unmatch", "depression_speech/__init__.py")
    if probe.returncode != 0:
        pytest.skip("not a git checkout, so tracking cannot be checked")
    tracked = set(_git("ls-files", "depression_speech", "app", "tests").stdout.split())
    on_disk = {p.relative_to(PROJECT_ROOT).as_posix()
               for folder in ("depression_speech", "app")
               for p in (PROJECT_ROOT / folder).glob("*.py")}
    assert on_disk, "no source modules found"
    missing = sorted(on_disk - tracked)
    assert not missing, (
        "these source files are not in git, so the deploy host will not have "
        f"them: {missing}")


def test_predict_and_tone_import_in_a_fresh_interpreter():
    code = (
        "import depression_speech, depression_speech.predict as p, "
        "depression_speech.tone as t; "
        "print(depression_speech.__file__)"
    )
    # -E -s: ignore PYTHONPATH and the user site-packages, so only the
    # checkout itself can provide the package.
    result = subprocess.run([sys.executable, "-E", "-s", "-c", code],
                            cwd=str(PROJECT_ROOT), capture_output=True,
                            text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert Path(result.stdout.strip()).resolve().is_relative_to(PROJECT_ROOT)
