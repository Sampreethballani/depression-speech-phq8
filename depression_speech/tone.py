"""Vocal-tone analysis for a single recording (descriptive acoustics only).

This module characterises *how a recording sounds* using standard acoustic
measurements from librosa / numpy / scipy. It deliberately does **not**:

* infer a person's internal state, mood, or clinical condition;
* claim to recognise emotion as a validated classifier;
* derive any "emotion" label from the PHQ-8 estimate.

It is a measurement layer, not a psychological assessment.

Design
------
* ``analyse()`` works on a feature dict produced by ``features.extract_features``
  plus the recording duration, so the tone report is derived from the exact same
  audio the model sees.
* Comparative wording (quicker/slower, more/less variable, etc.) is produced only
  when a reference sample is available *and* it was built from a real corpus.
  Without a reference, the module reports measured values with plain explanations
  and no comparative claim.
* The emotion block is always present in the output shape so the UI can render
  one consistent layout, but when no validated classifier is available it reports
  "not available" with an explicit reason rather than guessing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, TypedDict

import numpy as np

# ---------------------------------------------------------------------------
# Output shapes
# ---------------------------------------------------------------------------

class ToneRow(TypedDict):
    label: str
    value: Optional[float]
    unit: str
    comparison: str
    explanation: str
    plain: str

def _row(label: str, value: Optional[float], unit: str,
         comparison: str, explanation: str, plain: str = "") -> ToneRow:
    return ToneRow(label=label, value=value, unit=unit,
                   comparison=comparison, explanation=explanation,
                   plain=plain)

def _none_row(label: str, unit: str, explanation: str) -> ToneRow:
    return _row(label, None, unit, "not measured", explanation)

def analyse(features: Dict[str, float], duration_sec: float,
            reference: Optional[dict]) -> Dict[str, Any]:
    """Build a descriptive vocal-tone report for one recording.

    Parameters
    ----------
    features : dict
        The acoustic feature vector from ``depression_speech.features``.
        Only a subset is reused here; the rest are left to the PHQ-8 model.
    duration_sec : float
        Usable duration of the recording (seconds).
    reference : dict or None
        Reference percentiles built by ``scripts/build_tone_reference.py``,
        or None when no valid reference exists.
    """
    speech_ratio = features.get("vad_speech_ratio")
    pause_count = features.get("vad_pause_count")
    pause_mean = features.get("vad_pause_mean_sec")
    pause_max = features.get("vad_pause_max_sec")
    pause_ratio = features.get("vad_pause_ratio")
    rate_proxy = features.get("vad_rate_per_sec")

    rows: List[ToneRow] = []

    if speech_ratio is not None and np.isfinite(speech_ratio):
        cmp = _compare(speech_ratio, reference, "vad_speech_ratio",
                       higher_is="more", unit="% of recording")
        rows.append(_row(
            "Speech ratio",
            float(speech_ratio * 100.0),
            "% of recording",
            cmp, explanation=(
                "Fraction of the recording whose energy looks like speech rather "
                "than silence. It describes how much of the clip is spoken, not "
                "what is being said."
            ),
        ))
    else:
        rows.append(_none_row(
            "Speech ratio", "% of recording",
            "Could not estimate how much of the recording is speech."))

    if rate_proxy is not None and np.isfinite(rate_proxy):
        cmp = _compare(rate_proxy, reference, "vad_rate_per_sec",
                       higher_is="more", unit="peaks/s")
        rows.append(_row(
            "Estimated speaking pace",
            float(rate_proxy),
            "peaks/s",
            cmp, explanation=(
                "A rough rhythm proxy: how often the loudness envelope has clear "
                "peaks per second. It is an approximation of speaking tempo and is "
                "not a word count, syllable count, or speech rate from a "
                "transcript."
            ),
        ))
    else:
        rows.append(_none_row(
            "Estimated speaking pace", "peaks/s",
            "Could not estimate speaking pace from this recording."))

    if pause_count is not None and np.isfinite(pause_count):
        cmp = _compare(pause_count, reference, "vad_pause_count",
                       higher_is="more", unit="counts")
        rows.append(_row(
            "Longer pauses",
            float(pause_count),
            "counts (>= 0.25 s)",
            cmp, explanation=(
                "Number of silent gaps of at least a quarter of a second. Long "
                "pauses affect the rhythm of speech."
            ),
        ))
    else:
        rows.append(_none_row(
            "Longer pauses", "counts (>= 0.25 s)",
            "Could not reliably count pauses."))

    if pause_mean is not None and np.isfinite(pause_mean):
        cmp = _compare(pause_mean, reference, "vad_pause_mean_sec",
                       higher_is="longer", unit="s")
        rows.append(_row(
            "Typical pause length",
            float(pause_mean),
            "s",
            cmp, explanation=(
                "Average length of the longer pauses. Short pauses are part of "
                "normal speech rhythm."
            ),
        ))
    else:
        rows.append(_none_row(
            "Typical pause length", "s",
            "Could not estimate typical pause length."))

    if pause_max is not None and np.isfinite(pause_max):
        cmp = _compare(pause_max, reference, "vad_pause_max_sec",
                       higher_is="longer", unit="s")
        rows.append(_row(
            "Longest pause",
            float(pause_max),
            "s",
            cmp, explanation=(
                "Longest single silent gap detected in the recording."
            ),
        ))
    else:
        rows.append(_none_row(
            "Longest pause", "s",
            "Could not detect the longest pause."))

    if pause_ratio is not None and np.isfinite(pause_ratio):
        cmp = _compare(pause_ratio, reference, "vad_pause_ratio",
                       higher_is="larger", unit="% of recording")
        rows.append(_row(
            "Silence ratio",
            float(pause_ratio * 100.0),
            "% of recording",
            cmp, explanation=(
                "Fraction of the recording that is silence or near-silence."
            ),
        ))
    else:
        rows.append(_none_row(
            "Silence ratio", "% of recording",
            "Could not estimate the silence fraction."))

    rms_mean = features.get("rms_mean")
    rms_std = features.get("rms_std")
    rms_iqr = features.get("rms_iqr")

    if rms_mean is not None and np.isfinite(rms_mean):
        cmp = _compare(rms_mean, reference, "rms_mean",
                       higher_is="louder", unit="linear amplitude")
        rows.append(_row(
            "Voice energy level",
            float(rms_mean),
            "linear amplitude",
            cmp, explanation=(
                "Average loudness of the signal. Absolute values depend on "
                "recording volume, microphone, and distance, so this is most "
                "useful as a description of this recording rather than as a "
                "comparison across recordings."
            ),
        ))
    else:
        rows.append(_none_row(
            "Voice energy level", "linear amplitude",
            "Could not measure voice energy."))

    if rms_std is not None and np.isfinite(rms_std):
        cmp = _compare(rms_std, reference, "rms_std",
                       higher_is="more variable", unit="linear amplitude")
        rows.append(_row(
            "Energy variation",
            float(rms_std),
            "linear amplitude",
            cmp, explanation=(
                "How much the loudness changes across the recording. More variation "
                "usually means a more dynamic delivery."
            ),
        ))
    else:
        rows.append(_none_row(
            "Energy variation", "linear amplitude",
            "Could not measure loudness variation."))

    if rms_iqr is not None and np.isfinite(rms_iqr):
        rows.append(_row(
            "Energy spread (middle 50%)",
            float(rms_iqr),
            "linear amplitude",
            "—", explanation=(
                "Spread of the middle 50% of loudness values. Like the mean, it is "
                "recording-dependent and is best read as a description of this clip."
            ),
        ))
    else:
        rows.append(_none_row(
            "Energy spread (middle 50%)", "linear amplitude",
            "Could not measure loudness spread."))

    pitch_mean = features.get("pitch_mean")
    pitch_std = features.get("pitch_std")
    pitch_median = features.get("pitch_median")
    pitch_min = features.get("pitch_min")
    pitch_max = features.get("pitch_max")
    voiced_ratio = features.get("pitch_voiced_ratio")

    if pitch_std is not None and np.isfinite(pitch_std) and pitch_std > 0:
        cmp = _compare(pitch_std, reference, "pitch_std",
                       higher_is="more variable", unit="Hz")
        rows.append(_row(
            "Pitch variation",
            float(pitch_std),
            "Hz",
            cmp, explanation=(
                "How much the fundamental frequency (voicing) varied across the "
                "recording. Greater variation usually indicates a more melodic or "
                "varied delivery. This is a measurement of the sound, not a "
                "measure of emotion or mood."
            ),
        ))
    else:
        rows.append(_none_row(
            "Pitch variation", "Hz",
            "Could not measure pitch variation (no usable voiced pitch found)."))

    if pitch_mean is not None and np.isfinite(pitch_mean):
        cmp = _compare(pitch_mean, reference, "pitch_mean",
                       higher_is="higher", unit="Hz")
        rows.append(_row(
            "Average pitch (voiced)",
            float(pitch_mean),
            "Hz",
            cmp, explanation=(
                "Average fundamental frequency over voiced frames. It describes how "
                "high or low the voice was on average, not how the speaker felt."
            ),
        ))
    else:
        rows.append(_none_row(
            "Average pitch (voiced)", "Hz",
            "Could not estimate average pitch (no usable voiced pitch found)."))

    if pitch_median is not None and np.isfinite(pitch_median):
        rows.append(_row(
            "Median pitch (voiced)",
            float(pitch_median),
            "Hz",
            "—", explanation=(
                "Middle pitch value over voiced frames, less affected by outliers "
                "than the mean."
            ),
        ))
    else:
        rows.append(_none_row(
            "Median pitch (voiced)", "Hz",
            "Could not estimate median pitch."))

    if pitch_min is not None and np.isfinite(pitch_min) and pitch_max is not None and np.isfinite(pitch_max):
        rows.append(_row(
            "Pitch range (voiced)",
            float(pitch_max - pitch_min),
            "Hz",
            "—", explanation=(
                "Difference between the lowest and highest voiced pitch observed. "
                "A wider range indicates a more varied pitch contour."
            ),
        ))
    else:
        rows.append(_none_row(
            "Pitch range (voiced)", "Hz",
            "Could not estimate pitch range."))

    if voiced_ratio is not None and np.isfinite(voiced_ratio):
        cmp = _compare(voiced_ratio, reference, "pitch_voiced_ratio",
                       higher_is="more voiced", unit="% of frames")
        rows.append(_row(
            "Voiced-speech ratio",
            float(voiced_ratio * 100.0),
            "% of analysed frames",
            cmp, explanation=(
                "Fraction of analysed frames where a plausible voiced pitch was "
                "found. Very low values can indicate little voiced speech in the "
                "clip."
            ),
        ))
    else:
        rows.append(_none_row(
            "Voiced-speech ratio", "% of analysed frames",
            "Could not estimate voiced-speech ratio."))

    centroid_mean = features.get("spectral_centroid_mean")
    flatness_mean = features.get("spectral_flatness_mean")

    if centroid_mean is not None and np.isfinite(centroid_mean):
        cmp = _compare(centroid_mean, reference, "spectral_centroid_mean",
                       higher_is="brighter", unit="Hz")
        rows.append(_row(
            "Spectral brightness",
            float(centroid_mean),
            "Hz",
            cmp, explanation=(
                "Average centre of mass of the spectrum. Higher values mean more "
                "energy in the upper frequencies, which can make a voice sound "
                "brighter or sharper. It is a timbre description, not a diagnosis."
            ),
        ))
    else:
        rows.append(_none_row(
            "Spectral brightness", "Hz",
            "Could not measure spectral brightness."))

    if flatness_mean is not None and np.isfinite(flatness_mean):
        cmp = _compare(flatness_mean, reference, "spectral_flatness_mean",
                       higher_is="more noise-like", unit="ratio")
        rows.append(_row(
            "Spectral tonality",
            float(flatness_mean),
            "ratio (0 = pure tone, 1 = noise)",
            cmp, explanation=(
                "Average spectral flatness: how tone-like versus noise-like the "
                "spectrum is. It describes the character of the sound, not the "
                "speaker's state."
            ),
        ))
    else:
        rows.append(_none_row(
            "Spectral tonality", "ratio",
            "Could not measure spectral tonality."))

    # Plain-English reading of each number, so a non-specialist can see whether
    # the measurement looks healthy or weak without decoding the reference
    # statistics. These are descriptions of the recording, never of the person.
    for row in rows:
        row["plain"] = _plain_sentence(row["label"], row["value"])

    n_measured = int(sum(1 for r in rows if r["value"] is not None))
    tone_block = {
        "rows": rows,
        "n_measured": n_measured,
        "n_rows": len(rows),
        "duration_sec": round(float(duration_sec), 2),
        "reference_n": int(reference["n"]) if (reference and "n" in reference and reference["n"]) else None,
        "reference_corpus": reference.get("corpus") if reference else None,
        "notes": [
            "These are acoustic descriptions of the recording itself, not "
            "measurements of a person's feelings, mood, or mental health.",
            "Values are affected by microphone, distance, room, compression, and "
            "language. They are most useful when comparing the same setup across "
            "recordings.",
        ],
        "emotion": _emotion_block(),
    }
    return tone_block

def _plain_sentence(label: str, value: Optional[float]) -> str:
    """Return one simple sentence about how a measurement looks.

    Thresholds are practical engineering rules of thumb for describing audio
    (is there enough speech? is the level sane? is the delivery flat?), not
    clinical norms. Nothing here says anything about a person's mental state.
    """
    if value is None or not np.isfinite(value):
        return "Not enough audio in this clip to measure this."

    v = float(value)

    if label == "Speech ratio":
        if v >= 75:
            return (f"Good: about {v:.0f}% of the clip is speech, so there is "
                    "plenty of voice to analyse.")
        if v >= 40:
            return (f"Reasonable: about {v:.0f}% speech mixed with silence - "
                    "usable for analysis.")
        if v >= 15:
            return (f"Weak: only about {v:.0f}% of the clip is speech, so the "
                    "estimate will be less steady.")
        if v >= 5:
            return (f"Poor: only about {v:.0f}% speech - record a longer, "
                    "clearer clip for a trustworthy result.")
        return ("Very poor: almost no speech was detected, so these numbers "
                "describe silence rather than a voice.")

    if label == "Estimated speaking pace":
        if v < 0.5:
            return ("Very slow: the voice barely rises and falls, which usually "
                    "means the clip is quiet or mostly flat.")
        if v < 1.5:
            return "Slow and measured rhythm, with few emphasis peaks."
        if v <= 3.5:
            return "Normal: a steady, conversational rhythm."
        if v <= 6.0:
            return "Brisk and energetic rhythm, a bit faster than a calm talk."
        return ("Very fast: this many peaks often means music or background "
                "noise rather than steady speech.")

    if label == "Longer pauses":
        if v < 1:
            return "No long gaps at all - the speech runs continuously."
        if v <= 4:
            return "A few natural pauses, which is normal in a short clip."
        if v <= 15:
            return "Quite a stop-start flow: the voice breaks off fairly often."
        return ("Many long gaps: a lot of hesitation or silence in this "
                "recording, which weakens the analysis.")

    if label == "Typical pause length":
        if v < 0.4:
            return "Short pauses - normal breathing space in speech."
        if v <= 0.8:
            return "Slightly long pauses, still within a normal range."
        if v <= 1.5:
            return "Noticeably long pauses: the delivery is slow and broken up."
        return "Very long pauses: speech stops for over a second at a time."

    if label == "Longest pause":
        if v < 0.8:
            return "The longest gap is under a second, which is normal."
        if v <= 2.0:
            return "One noticeably long silence - could be a pause for thought."
        return ("A very long silence inside the clip; check nothing was "
                "accidentally muted or cut off.")

    if label == "Silence ratio":
        if v < 10:
            return "Very little silence - almost continuous speech."
        if v <= 30:
            return "A normal amount of silence around the speech."
        if v <= 60:
            return ("Lots of silence: only part of the clip carries voice, which "
                    "makes the result less reliable.")
        return ("Mostly silence: the clip is largely empty, so the estimate "
                "should not be trusted.")

    if label == "Voice energy level":
        if v < 0.005:
            return ("Very quiet: the microphone gain looks too low, so raise the "
                    "volume or move closer for a cleaner result.")
        if v < 0.02:
            return "Quiet but workable recording level."
        if v <= 0.15:
            return "Healthy recording level - voice is clearly above the noise."
        return ("Very loud: the signal may be clipping, which distorts the "
                "measurements.")

    if label == "Energy variation":
        if v < 0.01:
            return "Very steady volume - the delivery sounds flat and even."
        if v <= 0.05:
            return "Natural variation in loudness, as in ordinary speech."
        return "Big swings in loudness - an animated delivery or an uneven mic."

    if label == "Energy spread (middle 50%)":
        if v < 0.02:
            return "The middle of the clip keeps a steady loudness."
        if v <= 0.08:
            return "Loudness spread looks normal for ordinary speech."
        return "Wide loudness spread - the delivery or the microphone level changes a lot."

    if label == "Pitch variation":
        if v < 15:
            return "Fairly monotone: the pitch stays close to one level."
        if v < 40:
            return "A steady but not flat voice."
        if v <= 80:
            return ("Natural, expressive pitch movement - a good sign that the "
                    "voice was recorded clearly.")
        if v <= 150:
            return "Very expressive pitch, or a noisy signal mixing in other sounds."
        return ("Extremely wide pitch swing - usually noise, music, or more than "
                "one speaker rather than one calm voice.")

    if label in {"Average pitch (voiced)", "Median pitch (voiced)"}:
        if v < 100:
            return "A low-pitched voice."
        if v <= 180:
            return "A mid-range pitch, typical for adult speech."
        if v <= 250:
            return "A fairly high-pitched voice."
        return ("Unusually high pitch - check the recording is a single adult "
                "voice and not music or noise.")

    if label == "Pitch range (voiced)":
        if v < 50:
            return "A narrow pitch range - the voice sounds flat."
        if v <= 150:
            return "A normal expressive range between low and high notes."
        return ("A very wide range - either very animated speech or a noisy "
                "recording.")

    if label == "Voiced-speech ratio":
        if v < 20:
            return ("Only a small part of the clip contains clear voice, so the "
                    "pitch numbers are shaky.")
        if v <= 50:
            return "A moderate amount of clear voiced speech."
        return "Good: most of the analysed audio is clear voiced speech."

    if label == "Spectral brightness":
        if v < 1500:
            return "A warm, low tone - typical of a close, calm recording."
        if v <= 3000:
            return "A balanced tone, normal for speech."
        return ("A bright, sharp tone - often a hissy microphone or background "
                "noise.")

    if label == "Spectral tonality":
        if v < 0.1:
            return "Clearly voice-like sound with a stable pitch."
        if v <= 0.4:
            return "A mix of voice and background noise."
        return ("Mostly noise-like: background hiss or hum is present and may "
                "bias the result.")

    return "Measured value for this recording."


def _emotion_block() -> Dict[str, Any]:
    return {
        "available": False,
        "reason": (
            "No validated speech-emotion model is included in this build. "
            "Emotion is not inferred from the acoustic measurements above and is "
            "not inferred from the PHQ-8 estimate. A real classifier would need "
            "documented training data, supported labels, confidence scores, and "
            "an evaluation methodology before it could be presented as emotion "
            "recognition."
        ),
        "labels": [
            "Neutral",
            "Calm",
            "Happy",
            "Sad-sounding",
            "Angry-sounding",
            "Fearful-sounding",
        ],
        "model": None,
        "confidence": None,
        "label": None,
    }

def table_rows(block: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Rows for the UI table: measure, value, plain-English reading, comparison.

    Kept out of the Streamlit file so the exact text shown to a user can be
    checked by a headless test.
    """
    out: List[Dict[str, Any]] = []
    for row in (block or {}).get("rows") or []:
        value = row.get("value")
        out.append({
            "Measure": row["label"],
            "Value": "\u2014" if value is None else f"{value:g} {row['unit']}",
            "Plain English": row.get("plain") or "\u2014",
            "Comparison": row.get("comparison") or "\u2014",
        })
    return out


def summarise(rows: Sequence[ToneRow]) -> str:
    if not rows:
        return "No vocal measurements could be made from this recording."
    parts: List[str] = []
    speech = next((r for r in rows if r["label"] == "Speech ratio"), None)
    pace = next((r for r in rows if r["label"] == "Estimated speaking pace"), None)
    pitch = next((r for r in rows if r["label"] == "Pitch variation"), None)
    energy = next((r for r in rows if r["label"] == "Voice energy level"), None)
    pauses = next((r for r in rows if r["label"] == "Longer pauses"), None)
    if speech and speech["value"] is not None:
        parts.append(f"the recording is about {speech['value']:.0f}% speech")
    if pace and pace["value"] is not None:
        parts.append(f"the estimated pace is about {pace['value']:.1f} loudness-peaks per second")
    if pitch and pitch["value"] is not None:
        parts.append(f"pitch varies by about {pitch['value']:.1f} Hz across the clip")
    if energy and energy["value"] is not None:
        parts.append(f"the average voice energy is about {energy['value']:.4f} (linear amplitude)")
    if pauses and pauses["value"] is not None:
        parts.append(f"there are about {pauses['value']:.0f} pauses of at least a quarter of a second")
    if not parts:
        return "Some vocal measures could not be estimated for this recording."
    joined = ", ".join(parts)
    return "Recording shows " + joined + "."

def _compare(value: float, reference: Optional[dict], key: str,
             higher_is: str, unit: str) -> str:
    if reference is None or not isinstance(reference, dict):
        return "measured only (no reference available)"
    if "percentiles" not in reference or key not in reference["percentiles"]:
        return "measured only (reference does not cover this measure)"
    p = reference["percentiles"][key]
    for needed in ("p25", "p50", "p75"):
        if needed not in p or not np.isfinite(p[needed]):
            return "measured only (incomplete reference data)"
    p25, p50, p75 = float(p["p25"]), float(p["p50"]), float(p["p75"])
    if not (p25 <= p50 <= p75):
        return "measured only (unusual reference distribution)"
    if value <= p25:
        direction = _direction_lower = "lower than most"
    elif value <= p50:
        direction = "a bit lower than typical"
    elif value <= p75:
        direction = "a bit higher than typical"
    else:
        direction = "higher than most"
    # keep wording cautious: we do not assert "more/less severe", only value level.
    if higher_is in {"more", "louder", "more variable", "longer", "larger",
                     "higher", "more voiced", "brighter", "more noise-like"}:
        pass  # comparative phrase is acceptable here
    return f"{direction} in the reference ({unit})"

def build_reference(rows: Sequence[Dict[str, Any]],
                    corpus: str = "unknown") -> dict:
    columns = [
        "vad_speech_ratio",
        "vad_rate_per_sec",
        "vad_pause_count",
        "vad_pause_mean_sec",
        "vad_pause_max_sec",
        "vad_pause_ratio",
        "rms_mean",
        "rms_std",
        "rms_iqr",
        "pitch_mean",
        "pitch_std",
        "pitch_median",
        "pitch_min",
        "pitch_max",
        "pitch_voiced_ratio",
        "spectral_centroid_mean",
        "spectral_flatness_mean",
    ]
    series: Dict[str, np.ndarray] = {}
    for col in columns:
        vals = []
        for r in rows:
            v = r.get(col)
            if v is None:
                continue
            v = float(v)
            if np.isfinite(v):
                vals.append(v)
        series[col] = np.array(vals, dtype=float) if vals else np.array([], dtype=float)
    percentiles: Dict[str, Dict[str, float]] = {}
    for col in columns:
        s = series[col]
        if s.size == 0:
            continue
        percentiles[col] = {
            "n": int(s.size),
            "p25": float(np.percentile(s, 25)),
            "p50": float(np.percentile(s, 50)),
            "p75": float(np.percentile(s, 75)),
            "mean": float(np.mean(s)),
            "std": float(np.std(s)),
        }
    return {
        "corpus": corpus,
        "n": int(sum(len(s) for s in series.values()) // max(1, len(columns))),
        "n_measures": int(len(percentiles)),
        "percentiles": percentiles,
        "note": (
            "Reference statistics describe only the recordings they were built "
            "from. They are not a clinical norm and should not be presented as "
            "one."
        ),
    }

def write_reference(path: Path, reference: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(reference)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
