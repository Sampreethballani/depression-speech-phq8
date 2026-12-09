"""Tests for the vocal-tone layer.

These tests exercise the descriptive acoustic analysis and the reference builder.
They do **not** test emotion recognition as a classifier, because this build does
not include a validated emotion model; the emotion block is checked only for
honest "not available" behaviour.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from depression_speech.config import resolve_path
from depression_speech.tone import (
    analyse,
    build_reference,
    summarise,
    write_reference,
)


def _sample_features_pulse():
    """A plausible-looking synthetic feature dict for a voiced pulse clip."""
    return {
        "mfcc01_mean": 0.1,
        "vad_speech_ratio": 0.62,
        "vad_rate_per_sec": 3.2,
        "vad_pause_count": 4,
        "vad_pause_mean_sec": 0.45,
        "vad_pause_max_sec": 1.1,
        "vad_pause_ratio": 0.28,
        "rms_mean": 0.012,
        "rms_std": 0.008,
        "rms_iqr": 0.01,
        "pitch_mean": 165.0,
        "pitch_std": 28.0,
        "pitch_median": 160.0,
        "pitch_min": 95.0,
        "pitch_max": 230.0,
        "pitch_voiced_ratio": 0.71,
        "spectral_centroid_mean": 1200.0,
        "spectral_flatness_mean": 0.06,
    }


def test_analyse_returns_full_structure():
    block = analyse(_sample_features_pulse(), 12.0, reference=None)
    assert isinstance(block, dict)
    assert "rows" in block
    assert "duration_sec" in block
    assert "notes" in block
    assert "emotion" in block
    assert isinstance(block["rows"], list)
    assert len(block["rows"]) > 0
    for row in block["rows"]:
        assert "label" in row
        assert "value" in row
        assert "unit" in row
        assert "comparison" in row
        assert "explanation" in row


def test_analyse_without_reference_keeps_wording_neutral():
    """No comparative wording may appear when no reference sample exists.

    Some descriptive measures (energy spread, median pitch, pitch range) have
    no single reference column on purpose; they use the dash placeholder for
    "no comparison", which is also non-comparative and therefore allowed.
    """
    block = analyse(_sample_features_pulse(), 12.0, reference=None)
    for row in block["rows"]:
        assert row["comparison"] in {"measured only",
                                     "measured only (no reference available)",
                                     "not measured", "\u2014"}
        assert "typical" not in row["comparison"]


def test_analyse_measures_known_labels():
    want = {
        "Speech ratio",
        "Estimated speaking pace",
        "Longer pauses",
        "Typical pause length",
        "Longest pause",
        "Silence ratio",
        "Voice energy level",
        "Energy variation",
        "Energy spread (middle 50%)",
        "Pitch variation",
        "Average pitch (voiced)",
        "Median pitch (voiced)",
        "Pitch range (voiced)",
        "Voiced-speech ratio",
        "Spectral brightness",
        "Spectral tonality",
    }
    got = {r["label"] for r in analyse(_sample_features_pulse(), 12.0, reference=None)["rows"]}
    missing = want - got
    assert not missing, f"missing tone measures: {missing}"


def test_analyse_handles_missing_values_gracefully():
    block = analyse({}, 2.0, reference=None)
    for row in block["rows"]:
        if row["value"] is None:
            assert row["comparison"] == "not measured"
        else:
            assert row["comparison"].startswith("measured")


def test_summarise_produces_readable_english():
    text = summarise(analyse(_sample_features_pulse(), 12.0, reference=None)["rows"])
    assert isinstance(text, str)
    assert len(text) > 20
    assert re.search(r"[a-zA-Z]", text)


def test_summarise_handles_empty_rows():
    assert summarise([]) == "No vocal measurements could be made from this recording."


def test_emotion_block_is_honest_when_no_classifier():
    block = analyse(_sample_features_pulse(), 12.0, reference=None)
    emotion = block["emotion"]
    assert isinstance(emotion, dict)
    assert emotion["available"] is False
    assert "reason" in emotion
    assert isinstance(emotion["reason"], str) and len(emotion["reason"]) > 40
    assert emotion.get("label") is None
    assert emotion.get("confidence") is None


def test_analyse_does_not_use_phq8_estimate():
    """The tone module should not receive or infer from a PHQ-8 score.

    We pass a completely neutral feature dict and confirm the emotion block stays
    honest; any emotion claim would be a bug here.
    """
    block = analyse({"rms_mean": 0.01}, 5.0, reference=None)
    assert block["emotion"]["available"] is False


def test_reference_uses_only_finite_values():
    rows = [
        {"vad_speech_ratio": 0.5, "rms_mean": 0.01},
        {"vad_speech_ratio": float("nan"), "rms_mean": 0.02},
        {"vad_speech_ratio": 0.7, "rms_mean": None},
        {"vad_speech_ratio": 0.6, "rms_mean": float("inf")},
    ]
    ref = build_reference(rows, corpus="test")
    assert ref["n_measures"] >= 2
    # Three finite vad_speech_ratio values (0.5, 0.7, 0.6); NaN is excluded.
    assert ref["percentiles"]["vad_speech_ratio"]["n"] == 3
    # Two finite rms_mean values (0.01, 0.02); None and +inf are excluded.
    assert ref["percentiles"]["rms_mean"]["n"] == 2
    assert np.isfinite(ref["percentiles"]["rms_mean"]["p50"])


def test_reference_percentiles_are_monotonic():
    rows = [{"vad_speech_ratio": float(i) / 10.0} for i in range(20)]
    ref = build_reference(rows, corpus="test")
    p = ref["percentiles"]["vad_speech_ratio"]
    assert p["p25"] <= p["p50"] <= p["p75"]


def test_write_reference_roundtrips():
    tmp = Path(__file__).resolve().parents[1] / ".tmp" / "tone_ref_test.json"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    try:
        ref = build_reference([{"vad_speech_ratio": 0.5}], corpus="test")
        write_reference(tmp, ref)
        payload = json.loads(tmp.read_text(encoding="utf-8"))
        assert payload["corpus"] == "test"
        assert payload["percentiles"]["vad_speech_ratio"]["n"] == 1
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def test_reference_without_inputs_is_still_valid_json(tmp_path: Path):
    """An honest empty reference should still be loadable by the app."""
    out = tmp_path / "tone_reference.json"
    ref = build_reference([], corpus="empty")
    write_reference(out, ref)
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["n"] == 0
    assert payload["n_measures"] == 0
    assert payload["corpus"] == "empty"
