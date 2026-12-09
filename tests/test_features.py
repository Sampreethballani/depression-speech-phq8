"""Feature extraction tests: stable names, finiteness, explicit NaN policy."""

from __future__ import annotations

import numpy as np
import pytest

from depression_speech.features import (STATS, expected_feature_names,
                                        extract_features)

FPARAMS = {"n_mfcc": 20, "n_fft": 512, "hop_length": 256, "n_mels": 40,
           "fmin": 60.0, "fmax": 400.0, "pitch_hop_length": 512,
           "min_pause_sec": 0.25}
SR = 16000


def test_feature_vector_is_fixed_length_and_deterministic(wav_path):
    import soundfile as sf
    y, sr = sf.read(wav_path, dtype="float32")
    a = extract_features(y, sr, FPARAMS)
    b = extract_features(y, sr, FPARAMS)
    assert list(a.keys()) == list(b.keys())          # identical order/names
    assert all(np.isclose(a[k], b[k], equal_nan=True) for k in a)
    assert len(a) > 150
    assert len(set(a.keys())) == len(a)              # names unique


def test_expected_feature_names_match_extraction(wav_path):
    import soundfile as sf
    y, sr = sf.read(wav_path, dtype="float32")
    actual = list(extract_features(y, sr, FPARAMS).keys())
    assert expected_feature_names(SR, FPARAMS) == actual


def test_no_infinite_values(wav_path):
    import soundfile as sf
    y, sr = sf.read(wav_path, dtype="float32")
    feats = extract_features(y, sr, FPARAMS)
    for k, v in feats.items():
        assert np.isfinite(v) or np.isnan(v), f"{k} is +/-inf: {v}"


def test_mfcc_and_core_stats_present(wav_path):
    import soundfile as sf
    y, sr = sf.read(wav_path, dtype="float32")
    feats = extract_features(y, sr, FPARAMS)
    for i in (1, 10, 20):
        for stat in STATS:
            assert f"mfcc{i:02d}_{stat}" in feats
    for prefix in ("rms", "zcr", "spectral_centroid", "spectral_bandwidth",
                   "spectral_rolloff", "spectral_flatness", "pitch"):
        for stat in STATS:
            assert f"{prefix}_{stat}" in feats
    for key in ("pitch_voiced_ratio", "vad_speech_ratio", "vad_pause_count",
                "vad_pause_mean_sec", "vad_pause_max_sec", "vad_pause_ratio",
                "vad_rate_per_sec"):
        assert key in feats


def test_speech_signal_yields_voiced_pitch_and_pauses(wav_path):
    import soundfile as sf
    y, sr = sf.read(wav_path, dtype="float32")
    feats = extract_features(y, sr, FPARAMS)
    # speech-like harmonic input -> voiced frames should be found
    assert np.isfinite(feats["pitch_mean"])
    assert 60.0 <= feats["pitch_mean"] <= 400.0
    assert feats["pitch_voiced_ratio"] > 0.2
    # the fixture contains a1 s silence gap -> at least one pause >=0.25 s
    assert feats["vad_pause_count"] >= 1
    assert feats["vad_speech_ratio"] < 1.0


def test_silence_yields_nan_pitch_not_arbitrary_values():
    # Extraction itself must never invent values: silent input -> NaN pitch,
    # which the training-time imputer handles using training data only.
    silence = np.zeros(int(SR * 3.0), dtype=np.float32)
    feats = extract_features(silence, SR, FPARAMS)
    assert np.isnan(feats["pitch_mean"])
    assert feats["pitch_voiced_ratio"] == 0.0
    assert feats["vad_speech_ratio"] == 0.0


def test_names_do_not_depend_on_signal():
    short = np.zeros(int(SR * 0.6), dtype=np.float32)
    noisy = (np.random.default_rng(0).standard_normal(int(SR * 4))
             .astype(np.float32) * 0.1)
    assert (list(extract_features(short, SR, FPARAMS).keys())
            == list(extract_features(noisy, SR, FPARAMS).keys()))
