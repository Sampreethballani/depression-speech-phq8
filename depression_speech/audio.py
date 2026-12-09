"""Audio loading and validation.

The same ``preprocess_audio`` function is used for training and for
prediction on new recordings, so the model always sees identically
processed signals: decoded, converted to mono, resampled to the configured
rate, and validated. No filtering or enhancement is applied - only the
transformations needed to make recordings comparable (mono + resampling).
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np

try:
    import librosa
except Exception as exc:  # pragma: no cover - import environment issue
    raise ImportError(f"librosa is required for audio processing: {exc}")


class AudioValidationError(Exception):
    """Raised when a recording cannot be used (missing, corrupt, silent...).

    The message is user-facing and is shown directly in the Streamlit app.
    """


def probe_duration_sec(path: str | Path) -> float | None:
    """Read the duration from the file header, without decoding the audio.

    Returns ``None`` when the header cannot be read (e.g. an unsupported
    format), so the caller can fall back to full decoding. This makes the
    length check cheap enough to run before any heavy processing.
    """
    try:
        import soundfile as sf
        info = sf.info(str(path))
        if info.samplerate > 0 and info.frames > 0:
            return float(info.frames) / float(info.samplerate)
    except Exception:
        return None
    return None


def load_audio(path: str | Path, target_sr: int, mono: bool = True) -> Tuple[np.ndarray, int]:
    """Decode an audio file into a float waveform at ``target_sr``."""
    path = Path(path)
    if not path.exists():
        raise AudioValidationError(f"Audio file not found: {path}")
    if path.stat().st_size == 0:
        raise AudioValidationError(f"Audio file is empty (0 bytes): {path.name}")
    try:
        y, sr = librosa.load(str(path), sr=target_sr, mono=mono)
    except AudioValidationError:
        raise
    except Exception as exc:
        raise AudioValidationError(
            f"Could not decode '{path.name}' as audio: {exc}"
        ) from exc
    if y.size == 0:
        raise AudioValidationError(f"Audio file contains no samples: {path.name}")
    if not np.all(np.isfinite(y)):
        raise AudioValidationError(
            f"Audio file contains non-finite samples (corrupted): {path.name}"
        )
    return y, int(sr)


def validate_waveform(
    y: np.ndarray,
    sr: int,
    min_duration_sec: float = 10.0,
    silence_db: float = -60.0,
    max_duration_sec: float | None = None,
) -> float:
    """Check that a waveform is usable and return its duration in seconds."""
    if y.size == 0:
        raise AudioValidationError("Waveform contains no samples.")
    duration = y.size / float(sr)
    if duration < float(min_duration_sec):
        raise AudioValidationError(
            f"Recording too short: {duration:.1f}s < required minimum "
            f"{float(min_duration_sec):.1f}s. The model expects sustained speech."
        )
    rms = float(np.sqrt(np.mean(np.square(y))))
    if rms <= 0.0 or not np.isfinite(rms):
        raise AudioValidationError(
            "Recording is silent (no measurable signal energy)."
        )
    rms_db = 20.0 * np.log10(rms)
    if rms_db < float(silence_db):
        raise AudioValidationError(
            f"Recording is effectively silent ({rms_db:.1f} dBFS < "
            f"{float(silence_db):.1f} dBFS threshold)."
        )
    if max_duration_sec is not None and duration > float(max_duration_sec):
        # Documented handling of extreme durations: analysis is capped.
        duration = float(max_duration_sec)
    return duration


def preprocess_audio(path: str | Path, audio_cfg: dict) -> Tuple[np.ndarray, int, float]:
    """Full, shared preprocessing step.

    Returns ``(y, sr, usable_duration_sec)``. Raises AudioValidationError
    with a clear message for missing, empty, corrupt, too short or silent
    recordings. Used identically by the training pipeline and the app.
    """
    sr_target = int(audio_cfg.get("sample_rate", 16000))
    y, sr = load_audio(path, target_sr=sr_target, mono=True)
    max_dur = audio_cfg.get("max_duration_sec")
    if max_dur is not None:
        limit = int(float(max_dur) * sr)
        if y.size > limit:
            y = y[:limit]
    duration = validate_waveform(
        y,
        sr,
        min_duration_sec=float(audio_cfg.get("min_duration_sec", 10.0)),
        silence_db=float(audio_cfg.get("silence_db", -60.0)),
    )
    return y, sr, duration
