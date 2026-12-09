"""Streamlit web app: Depression Severity Prediction from Speech Signals.

Run from the project root:

    streamlit run app/streamlit_app.py

The app only displays estimates produced by the locally trained model and
clearly states that this is an educational research prototype, not a
diagnostic tool. It contains no emotion model.

Deployment (Render): the entry point, the model bundle path and the config are
all relative to the repository root, so no absolute local path is needed.
"""

from __future__ import annotations

import hmac
import os
import sys
import tempfile
from pathlib import Path

# Streamlit executes this file as a script, so the project root is not on
# sys.path when the entry point lives in a sub-directory. Add it explicitly,
# derived from this file's location so it works in any checkout.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from depression_speech import predict as predict_module
from depression_speech.audio import AudioValidationError
from depression_speech.predict import (MIN_ANALYSIS_SECONDS, ModelNotFoundError,
                                       bundle_summary, max_audio_seconds,
                                       predict_audio)
from depression_speech.tone import table_rows as tone_table_rows

st.set_page_config(
    page_title="Depression Severity Prediction from Speech Signals",
    page_icon="🎙️",
    layout="wide",
)

# Hard upload cap. A 20-minute 16 kHz mono WAV is about 38 MB; 50 MB leaves
# room for a longer interview without allowing unbounded uploads.
MAX_UPLOAD_MB = 50
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024

# Optional access password. It is read from the environment at page load, so
# it can be changed in the hosting dashboard without a code change. No password
# is stored in this file.
PASSWORD_ENV = "APP_PASSWORD"


def _password_gate() -> bool:
    """True when the visitor may use the app.

    If ``APP_PASSWORD`` is not set, the app is open (returns True at once).
    """
    expected = os.environ.get(PASSWORD_ENV, "").strip()
    if not expected:
        return True
    entered = st.text_input("Access password", type="password",
                            key="app_password_input")
    if not entered:
        st.info("This app is protected. Enter the access password to continue.")
        return False
    if not hmac.compare_digest(entered, expected):
        st.error("Wrong password. Check the value and try again.")
        return False
    return True

DISCLAIMER = (
    "**Educational / research prototype - not a medical device.** "
    "This app estimates a PHQ-8 questionnaire score from acoustic patterns in "
    "a voice recording. It **cannot diagnose depression**. Scores derived "
    "from speech carry substantial uncertainty, are influenced by recording "
    "conditions, language, health and context, and must never be used as the "
    "basis for a clinical decision. If you are struggling, contact a "
    "qualified health professional or a local support line."
)

# PHQ-8 bands, exactly as published with the instrument. The app only repeats
# the band name and range of the estimate; it never adds a mood or emotion
# label, because no validated emotion model exists in this project.
BAND_HELP = {
    "Minimal": "PHQ-8 0-4: minimal depressive symptom range.",
    "Mild": "PHQ-8 5-9: mild range.",
    "Moderate": "PHQ-8 10-14: moderate range (common screening cut-off is >= 10).",
    "Moderately severe": "PHQ-8 15-19: moderately severe range.",
    "Severe": "PHQ-8 20-24: severe range.",
}

SEVERITY_DESCRIPTION = {
    "Minimal": "the lowest of the five PHQ-8 severity bands.",
    "Mild": "the second of the five PHQ-8 severity bands.",
    "Moderate": "the middle PHQ-8 severity band, at the common screening cut-off.",
    "Moderately severe": "the fourth of the five PHQ-8 severity bands.",
    "Severe": "the highest of the five PHQ-8 severity bands.",
}


def _bundle_path_text() -> str:
    from depression_speech.config import load_config, resolve_path
    return str(resolve_path(load_config()["model_path"]))


@st.cache_resource(show_spinner=False)
def _get_bundle(path_str: str):
    """Load the trained model once per app run."""
    # Called through the module so the missing-bundle path stays testable.
    return predict_module.load_bundle(path_str)


def _bundle_or_none():
    path = Path(_bundle_path_text())
    if not path.exists():
        return None, path
    try:
        return _get_bundle(str(path)), path
    except ModelNotFoundError:
        return None, path


def _fmt(value) -> str:
    try:
        if value is None or pd.isna(value):
            return "n/a"
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return "n/a"


def _sidebar(bundle, bundle_path: Path) -> None:
    st.sidebar.title("🎙️ Speech → PHQ-8")
    st.sidebar.markdown(
        "**Dataset:** DAIC-WOZ (USC ICT) clinical interviews, participant "
        "audio at 16 kHz, PHQ-8 questionnaire labels. The licensed audio is "
        "not included in this repository.\n\n"
        "**Pipeline:** audio validation → acoustic features (MFCC, energy, "
        "spectral, pitch, pauses) → regression model trained locally."
    )
    if bundle is None:
        st.sidebar.error(
            "No trained model found at "
            f"`{bundle_path}`.\n\nThe app cannot produce estimates without it. "
            "Training needs the licensed DAIC-WOZ corpus:\n\n"
            "```\npython -m depression_speech train\n```"
        )
        return

    summary = bundle_summary(bundle)
    m = summary["metrics"]
    st.sidebar.subheader("Model")
    st.sidebar.write(f"**Algorithm:** {summary['model_name']}")
    st.sidebar.write(f"**Trained:** {summary['trained_at']}")
    ds = summary["dataset"] or {}
    st.sidebar.write(f"**Sessions used:** {ds.get('n_labeled_sessions', 'n/a')} "
                     f"(processed: {ds.get('n_sessions_processed', 'n/a')})")
    st.sidebar.write(f"**Split:** {summary['split_mode']} "
                     f"· holdout `{m.get('holdout_partition')}`")

    hr = m.get("holdout_regression", {})
    st.sidebar.subheader("Held-out accuracy")
    st.sidebar.write(f"MAE **{hr.get('mae', float('nan')):.2f}** PHQ-8 points "
                     f"(n = {hr.get('n', 'n/a')})")
    st.sidebar.write(f"RMSE {hr.get('rmse', float('nan')):.2f} · "
                     f"R² {_fmt(hr.get('r2'))} · r {_fmt(hr.get('pearson_r'))}")
    base = m.get("baseline_dummy", {}).get("holdout_regression", {})
    st.sidebar.caption(f"Baseline (mean predictor) MAE: "
                       f"{base.get('mae', float('nan')):.2f}")

    with st.sidebar.expander("Known weakness: severe cases are underestimated"):
        st.markdown(
            "- Estimates cluster toward the middle of the 0-24 range, so high "
            "scores are pulled down and low scores are pulled up.\n"
            "- In our held-out check, the most severe case (true score in the "
            "20-24 band) was estimated at **6.5**.\n"
            "- A low estimate therefore does **not** rule out severe symptoms."
        )

    with st.sidebar.expander("Top model weights (not clinical cues)"):
        imp = summary.get("importance") or []
        if imp:
            st.bar_chart(pd.Series({d["feature"]: d["weight"]
                                    for d in imp}).sort_values())
            st.caption("Relative influence inside the model. Individual "
                       "acoustic features do not identify depression.")
        else:
            st.caption("No importance available for this model type.")

    with st.sidebar.expander("About / limitations"):
        st.markdown(
            "- Target: **PHQ-8 total score (0-24)** from DAIC-WOZ labels.\n"
            "- One session per participant; splits are participant-level, so "
            "no participant appears in two partitions.\n"
            "- The held-out set is tiny (n=6), so held-out numbers are "
            "indicative only.\n"
            "- Interview audio contains the virtual interviewer as well as "
            "the participant; no speaker separation is applied.\n"
            "- English-language interviews from a specific study "
            "population; generalisation to other languages, microphones or "
            "populations is untested.\n"
            "- No emotion recognition. Emotion is out of scope; no validated "
            "emotion model is bundled."
        )


def _render_result(result: dict) -> None:
    band = result["band"]
    left, right = st.columns([2, 3])
    with left:
        st.metric("Estimated PHQ-8 score",
                  f"{result['phq8_estimate']:.1f}",
                  help=f"Model: {result['model_name']}; raw model output "
                       f"{result['raw_estimate']:.1f} clipped to 0-24.")
        st.write(f"**Severity band:** {band['label']} ({band['range']})")
        st.caption(f"Severity description: this estimate is in the "
                   f"{band['label']} band - "
                   f"{SEVERITY_DESCRIPTION.get(band['label'], '')} "
                   "No mood or emotion label is derived from it.")
        if result["above_screening_threshold"]:
            st.warning(
                f"The estimate is **at or above the screening threshold "
                f"({result['screening_threshold']})**. This is a model output, "
                "not a diagnosis - only a clinician can assess depression."
            )
        else:
            st.success(
                f"Estimate is below the screening threshold "
                f"({result['screening_threshold']}). This does not rule out "
                "depression either."
            )
    with right:
        err = result.get("typical_error_mae")
        n = result.get("typical_error_n")
        if err:
            st.write(f"**Typical error on held-out data:** ± {err:.1f} "
                     f"PHQ-8 points (MAE"
                     + (f", n = {n}" if n else "") +
                     ") - treat the estimate accordingly.")
        st.progress(min(max(result["phq8_estimate"] / 24.0, 0.0), 1.0),
                    text=f"0 (minimal) → 24 (severe): {band['label']}")
        st.caption(f"Recording analysed: {result['duration_sec']} s · "
                   f"{result['n_features']} acoustic features · "
                   f"file `{result.get('audio_name', 'upload')}`")
        if result["clipped"]:
            st.caption("The raw model output was outside 0-24 and was "
                       "clipped to the valid questionnaire range.")
        if result.get("short_recording") and result.get("short_recording_note"):
            st.warning(result["short_recording_note"])

    with st.expander("What each band means"):
        for label, text in BAND_HELP.items():
            st.write(f"- {text}" + ("  ← current" if label == band["label"] else ""))

    _render_tone(result)


def _render_tone(result: dict) -> None:
    """Render the descriptive vocal-tone block returned by predict_audio."""
    tone_block = result.get("tone")
    if not tone_block:
        return

    st.divider()
    st.subheader("How the recording sounded")
    reference_n = tone_block.get("reference_n")
    if reference_n:
        st.caption(
            "Measured acoustic descriptions of this recording, with a plain-"
            f"English reading of each number (reference sample: {reference_n} "
            "interviews). These describe the voice, not the person."
        )
    else:
        st.caption("Measured acoustic descriptions of this recording. No "
                   "reference sample is installed, so no comparison with other "
                   "recordings is shown.")

    rows = tone_block.get("rows") or []
    table = tone_table_rows(tone_block)
    if table:
        st.dataframe(table, hide_index=True, width="stretch")

    with st.expander("What these measurements mean"):
        for row in rows:
            st.write(f"- **{row['label']}** — {row['explanation']}")
        for note in tone_block.get("notes", []):
            st.caption(note)
        st.caption(
            "Emotion recognition is out of scope for this project: no validated "
            "emotion classifier is bundled, and no emotion label is inferred "
            "from these numbers or from the PHQ-8 estimate."
        )


def _analyse_bytes(data: bytes, filename: str, bundle) -> None:
    """Score one uploaded recording. The temp file is always deleted."""
    suffix = Path(filename or "recording.wav").suffix or ".wav"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        tmp.write(data)
        tmp.close()
        with st.spinner("Extracting acoustic features..."):
            result = predict_audio(tmp.name, bundle=bundle)
        result["audio_name"] = Path(filename or "upload").name
    except AudioValidationError as exc:
        st.error(f"❌ {exc}")
    except Exception as exc:  # unexpected, but never crash the app
        st.error(f"Prediction failed: {exc}")
    else:
        _render_result(result)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def main() -> None:
    st.title("Depression Severity Prediction from Speech Signals")
    st.info(DISCLAIMER)

    # Stop before any model work when a password is required and not given.
    if not _password_gate():
        st.stop()

    bundle, bundle_path = _bundle_or_none()
    _sidebar(bundle, bundle_path)

    if bundle is None:
        st.error(
            "**Setup incomplete:** the trained model bundle is missing, so no "
            "estimate can be produced. The app is installed correctly; it only "
            "needs `artifacts/model_bundle.joblib`. Training needs the licensed "
            "DAIC-WOZ corpus - see README.md, section *Training*."
        )
        st.stop()

    uploaded = st.file_uploader(
        "Upload a speech recording",
        type=["wav", "flac", "ogg", "mp3"],
        help=f"One person speaking, at least {MIN_ANALYSIS_SECONDS:.0f} seconds "
             f"(5-30 minutes matches the training data). Maximum length "
             f"{max_audio_seconds():.0f} seconds, maximum size "
             f"{MAX_UPLOAD_MB} MB.",
    )

    if uploaded is not None:
        data = uploaded.getvalue()
        suffix = Path(uploaded.name or "recording.wav").suffix or ".wav"
        if len(data) > MAX_UPLOAD_BYTES:
            st.error(f"File is too large ({len(data) / 1048576:.1f} MB). The "
                     f"limit is {MAX_UPLOAD_MB} MB.")
        else:
            st.audio(data, format=f"audio/{suffix.lstrip('.')}")
            if st.button("Analyse recording", type="primary"):
                _analyse_bytes(data, uploaded.name, bundle)
    else:
        st.caption(f"Accepted formats: WAV, FLAC, OGG, MP3, up to "
                   f"{MAX_UPLOAD_MB} MB and {max_audio_seconds():.0f} seconds. "
                   "Recordings are processed in memory and never stored.")

    st.divider()
    st.caption(
        "Built on the DAIC-WOZ corpus (Distress Analysis Interview Corpus, "
        "USC ICT). The corpus audio is licensed and is not included here. "
        "PHQ-8: Kroenke et al., 2009. Estimates are for research and education "
        "only and are not a diagnosis."
    )


if __name__ == "__main__":
    main()
