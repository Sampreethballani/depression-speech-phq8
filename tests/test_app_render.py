"""Headless app test with Streamlit's own test runner.

Drives ``app/streamlit_app.py`` in a real (headless) Streamlit script run.
A browser upload cannot be simulated here, so the upload -> result path is
covered by the prediction tests; this test covers the page itself: the bundle
loads, the disclaimer shows, and no mood/emotion wording appears.
"""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def _all_text(at: AppTest) -> str:
    parts = []
    for name in ("markdown", "caption", "title", "subheader", "info", "warning",
                 "error", "success", "text"):
        try:
            elements = getattr(at, name)
        except Exception:
            continue
        for element in elements:
            parts.append(str(getattr(element, "value", "") or ""))
    # Text inside expanders is not exposed through the flat element lists.
    try:
        for expander in at.get("expander"):
            parts.append(str(getattr(expander, "label", "") or ""))
            for child in getattr(expander, "children", {}) or {}:
                parts.append(str(child))
    except Exception:
        pass
    parts.append(text_of_blocks(at))
    return "\n".join(parts)


def text_of_blocks(at: AppTest) -> str:
    """Best-effort dump of every element tree node that has text."""
    out = []

    def walk(node, depth=0):
        if depth > 12:
            return
        children = getattr(node, "children", None)
        if isinstance(children, dict):
            for value in children.values():
                walk(value, depth + 1)
        elif isinstance(children, (list, tuple)):
            for value in children:
                walk(value, depth + 1)
        text = getattr(node, "value", None)
        if isinstance(text, str):
            out.append(text)
        label = getattr(node, "label", None)
        if isinstance(label, str):
            out.append(label)

    for root_name in ("main", "sidebar"):
        try:
            walk(getattr(at, root_name))
        except Exception:
            continue
    return "\n".join(out)


def test_app_runs_and_shows_no_mood_label():
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not at.exception, at.exception
    text = _all_text(at).lower()
    assert "depression severity prediction from speech signals" in text
    assert "not a medical device" in text
    assert "mood" not in text
    assert "emotion recognition is out of scope" in text or \
        "no emotion recognition" in text
    assert "severe cases are underestimated" in text


def test_app_is_open_when_no_password_is_set(monkeypatch):
    monkeypatch.delenv("APP_PASSWORD", raising=False)
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not at.exception, at.exception
    assert len(at.text_input) == 0
    assert len(at.file_uploader) == 1
    assert "protected" not in _all_text(at).lower()


def test_app_blocks_until_the_password_is_entered(monkeypatch):
    import streamlit as st

    st.cache_resource.clear()
    monkeypatch.setenv("APP_PASSWORD", "test-only-password")

    at = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not at.exception, at.exception
    assert len(at.text_input) == 1
    assert len(at.file_uploader) == 0
    assert "protected" in _all_text(at).lower()

    at.text_input[0].set_value("wrong-password").run()
    assert len(at.file_uploader) == 0
    assert "wrong password" in _all_text(at).lower()

    at.text_input[0].set_value("test-only-password").run()
    assert not at.exception, at.exception
    assert len(at.file_uploader) == 1


def test_app_explains_missing_bundle_without_a_stack_trace(monkeypatch):
    import streamlit as st

    import depression_speech.predict as predict_module

    # st.cache_resource is process-wide, so the previous test may already have
    # cached the real bundle for this path.
    st.cache_resource.clear()

    def _missing(path_str):
        raise predict_module.ModelNotFoundError("no bundle")

    monkeypatch.setattr(predict_module, "load_bundle", _missing)
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not at.exception, at.exception
    text = _all_text(at).lower()
    assert "setup incomplete" in text or "no trained model" in text
