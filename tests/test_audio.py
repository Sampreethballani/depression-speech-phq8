"""Audio preprocessing tests: loading, validation, clear error messages."""

from __future__ import annotations

import numpy as np
import pytest

from depression_speech.audio import (AudioValidationError, load_audio,
                                     preprocess_audio, validate_waveform)

AUDIO_CFG = {"sample_rate": 16000, "min_duration_sec": 2.0,
             "silence_db": -40.0, "max_duration_sec": None}


def test_load_valid_wav(wav_path):
    y, sr = load_audio(wav_path, target_sr=16000)
    assert sr == 16000
    assert y.ndim == 1  # mono
    assert y.size == pytest.approx(6.0 * 16000, rel=0.01)
    assert np.all(np.isfinite(y))
    assert np.max(np.abs(y)) > 0.1


def test_stereo_is_converted_to_mono(stereo_wav):
    y, sr = load_audio(stereo_wav, target_sr=16000)
    assert y.ndim == 1
    assert sr == 16000


def test_resampling_to_target_rate(wav_path):
    y, sr = load_audio(wav_path, target_sr=8000)
    assert sr == 8000
    assert y.size == pytest.approx(6.0 * 8000, rel=0.02)


def test_missing_file_raises(tmp_path):
    with pytest.raises(AudioValidationError, match="not found"):
        load_audio(tmp_path / "nope.wav", 16000)


def test_empty_file_raises(empty_wav):
    with pytest.raises(AudioValidationError, match="empty"):
        load_audio(empty_wav, 16000)


def test_corrupt_file_raises(corrupt_wav):
    with pytest.raises(AudioValidationError, match="decode|corrupt"):
        load_audio(corrupt_wav, 16000)


def test_silent_recording_rejected(silent_wav):
    with pytest.raises(AudioValidationError, match="silent"):
        preprocess_audio(silent_wav, AUDIO_CFG)


def test_too_short_recording_rejected(short_wav):
    with pytest.raises(AudioValidationError, match="too short"):
        preprocess_audio(short_wav, AUDIO_CFG)


def test_validate_waveform_duration_threshold():
    y = np.zeros(100, dtype=np.float32)
    y[::2] = 0.5
    with pytest.raises(AudioValidationError, match="too short"):
        validate_waveform(y, sr=16000, min_duration_sec=10.0)
    # long enough but silent
    with pytest.raises(AudioValidationError, match="silent"):
        validate_waveform(np.zeros(16000 * 20, dtype=np.float32), sr=16000,
                          min_duration_sec=10.0)


def test_preprocess_applies_max_duration(wav_path):
    cfg = dict(AUDIO_CFG, max_duration_sec=3.0)
    y, sr, duration = preprocess_audio(wav_path, cfg)
    assert sr == 16000
    assert duration == pytest.approx(3.0, abs=0.05)
    assert y.size <= int(3.0 * sr) + 1
