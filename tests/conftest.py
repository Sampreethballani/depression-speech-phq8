"""Shared pytest fixtures for the depression_speech package.

All tests in this project use a small synthetic in-memory mini-dataset so the
tests can run anywhere without the real DAIC-WOZ audio. Numbers from these tests
are plumbing checks only and are never reported as research results.
"""

from __future__ import annotations

import io
import json
import wave
from pathlib import Path

import numpy as np
import pytest

from depression_speech.audio import AudioValidationError, preprocess_audio
from depression_speech.config import load_config


def synthetic_pulses(sr: int = 16000, duration_sec: float = 12.0,
                     voiced: bool = True, base_db: float = -12.0,
                     pitch_hz: float = 160.0) -> np.ndarray:
    """A deterministic, non-silent synthetic clip suitable for unit tests.

    It is not a realistic human voice and must never be used as evidence about
    real speech or depression. It exists only so tests can exercise the
    preprocessing and feature code paths without real audio.
    """
    n = int(sr * duration_sec)
    t = np.arange(n, dtype=np.float32) / sr
    env = 0.5 + 0.5 * np.sin(2 * np.pi * 1.2 * t)
    if voiced:
        tone = np.sin(2 * np.pi * pitch_hz * t, dtype=np.float32)
        voice = tone * env
    else:
        voice = np.random.RandomState(0).randn(n).astype(np.float32) * env
    level = 10 ** (base_db / 20.0)
    y = voice * level
    return y.astype(np.float32)


def speech_like(dur: float = 5.0, f0: float = 150.0, seed: int = 0,
                sr: int = 16000) -> np.ndarray:
    """Deterministic speech-like test signal: pulsed harmonics plus a little noise.

    It is synthetic plumbing-test audio, never real speech and never evidence
    about depression. It exists so the build -> train -> predict test can feed a
    fresh recording to the saved model.
    """
    rng = np.random.RandomState(seed)
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float32) / sr
    vibrato = 1.0 + 0.02 * np.sin(2 * np.pi * 4.0 * t)
    harmonics = sum(np.sin(2 * np.pi * f0 * k * vibrato * t) / k
                    for k in range(1, 4))
    envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 3.0 * t)
    envelope = envelope * (np.sin(2 * np.pi * 0.7 * t) > -0.85)
    y = 0.2 * harmonics.astype(np.float32) * envelope.astype(np.float32)
    y = y + 0.002 * rng.randn(n).astype(np.float32)
    return y.astype(np.float32)


def make_wav(path: Path, samples: np.ndarray, sr: int = 16000) -> Path:
    """Write a small mono WAV for tests that expect a real file on disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        max_val = float(np.max(np.abs(samples))) if samples.size else 1.0
        if max_val <= 0:
            max_val = 1.0
        ints = (samples / max_val * 32767.0).astype("<i2")
        wf.writeframes(ints.tobytes())
    return path


def silent_wav(path: Path, sr: int = 16000, duration_sec: float = 12.0) -> Path:
    return make_wav(path, np.zeros(int(sr * duration_sec), dtype=np.float32), sr=sr)


def low_volume_wav(path: Path, sr: int = 16000, duration_sec: float = 12.0,
                   db: float = -55.0) -> Path:
    return make_wav(path, synthetic_pulses(sr=sr, duration_sec=duration_sec,
                                           voiced=True, base_db=db), sr=sr)


@pytest.fixture
def cfg():
    return load_config()


# --------------------------------------------------------------------------- #
# Audio fixtures used by the audio / feature tests
# --------------------------------------------------------------------------- #

def _gap_signal(duration_sec: float = 6.0, gap_at: float = 2.0,
                gap_len: float = 1.0, sr: int = 16000) -> np.ndarray:
    """Speech-like synthetic clip with one silent gap of ``gap_len`` seconds.

    The gap makes the pause/VAD code paths testable. Synthetic only.
    """
    y = speech_like(dur=duration_sec, f0=150.0, seed=3, sr=sr)
    start = int(gap_at * sr)
    stop = int((gap_at + gap_len) * sr)
    y[start:stop] = 0.0
    return y


@pytest.fixture
def wav_path(tmp_path: Path) -> Path:
    """6 s mono 16 kHz WAV with one 1 s silence gap."""
    return make_wav(tmp_path / "sample.wav", _gap_signal(6.0))


@pytest.fixture
def stereo_wav(tmp_path: Path) -> Path:
    """6 s stereo WAV (same signal in both channels)."""
    y = _gap_signal(6.0)
    path = tmp_path / "stereo.wav"
    ints = np.stack([y, y], axis=1)
    ints = (ints / np.max(np.abs(ints)) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(ints.tobytes())
    return path


@pytest.fixture
def empty_wav(tmp_path: Path) -> Path:
    """A zero-byte file with a .wav name."""
    path = tmp_path / "empty.wav"
    path.write_bytes(b"")
    return path


@pytest.fixture
def corrupt_wav(tmp_path: Path) -> Path:
    """A file that is not audio at all."""
    path = tmp_path / "corrupt.wav"
    path.write_bytes(b"this is not a RIFF audio file" * 10)
    return path


@pytest.fixture
def silent_wav(tmp_path: Path) -> Path:
    """12 s of digital silence (rejected by the validator)."""
    return make_wav(tmp_path / "silent.wav",
                    np.zeros(12 * 16000, dtype=np.float32))


@pytest.fixture
def short_wav(tmp_path: Path) -> Path:
    """1 s clip: below any configured minimum duration."""
    return make_wav(tmp_path / "short.wav", speech_like(dur=1.0, seed=4))


# --------------------------------------------------------------------------- #
# Mini DAIC-WOZ-shaped dataset (synthetic) for dataset/build/train tests
# --------------------------------------------------------------------------- #

MINI_LABELS = {300: 2, 301: 6, 302: 11, 303: 14, 304: 19, 305: 23,
               306: 3, 307: 8, 308: 12, 309: 17}


@pytest.fixture(scope="session")
def mini_daic(tmp_path_factory) -> Path:
    """Tiny DAIC-WOZ-shaped tree: session folders, WAVs, split label CSVs.

    Layout and contents are synthetic test data only; the scores are made up
    and are never used as research results.
    """
    root = tmp_path_factory.mktemp("mini_daic")

    with_audio = [300, 301, 302, 303, 304, 305, 306, 307, 308, 309, 310, 313]
    for pid in with_audio:
        folder = root / f"{pid}_P"
        folder.mkdir(parents=True, exist_ok=True)
        y = speech_like(dur=12.0, f0=120.0 + (pid % 7) * 10.0, seed=pid)
        make_wav(folder / f"{pid}_AUDIO.wav", y)

    import pandas as pd

    train_rows = [(p, 1 if s >= 10 else 0, s) for p, s in MINI_LABELS.items()
                  if p <= 305]
    train_rows.append((311, 0, 5))          # labeled but has no audio file
    pd.DataFrame(train_rows, columns=["Participant_ID", "PHQ8_Binary", "PHQ8_Score"])
    pd.DataFrame(train_rows,
                 columns=["Participant_ID", "PHQ8_Binary", "PHQ8_Score"]
                 ).to_csv(root / "train_split_Depression_AVEC2017.csv",
                          index=False)

    dev_rows = [(p, 1 if s >= 10 else 0, s) for p, s in MINI_LABELS.items()
                if p > 305]
    dev_rows.append((313, 1, 30))           # out-of-range score: must be dropped
    pd.DataFrame(dev_rows,
                 columns=["Participant_ID", "PHQ8_Binary", "PHQ8_Score"]
                 ).to_csv(root / "dev_split_Depression_AVEC2017.csv", index=False)

    # Official test file carries IDs only, by design of the challenge.
    pd.DataFrame({"Participant_ID": [310, 312]}).to_csv(
        root / "test_split_Depression_AVEC2017.csv", index=False)
    return root


@pytest.fixture
def tmp_wav(tmp_path: Path):
    def _make(samples: np.ndarray, sr: int = 16000) -> Path:
        p = tmp_path / "recording.wav"
        return make_wav(p, samples, sr=sr)

    return _make


@pytest.fixture
def tmp_silent_wav(tmp_path: Path):
    def _make(duration_sec: float = 12.0, sr: int = 16000) -> Path:
        return silent_wav(tmp_path / "silent.wav", sr=sr, duration_sec=duration_sec)

    return _make


@pytest.fixture
def tmp_low_volume_wav(tmp_path: Path):
    def _make(duration_sec: float = 12.0, sr: int = 16000,
              db: float = -55.0) -> Path:
        return low_volume_wav(tmp_path / "quiet.wav", sr=sr,
                              duration_sec=duration_sec, db=db)

    return _make


@pytest.fixture
def voiced_samples():
    return synthetic_pulses(sr=16000, duration_sec=12.0, voiced=True,
                            base_db=-12.0, pitch_hz=160.0)


@pytest.fixture
def unvoiced_samples():
    return synthetic_pulses(sr=16000, duration_sec=12.0, voiced=False,
                            base_db=-12.0, pitch_hz=160.0)
