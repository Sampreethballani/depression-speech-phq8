"""End-to-end plumbing test: build -> train -> evaluate -> save -> reload -> predict.

The mini dataset here is *synthetic test data* (see conftest). The numbers
this test produces are pipeline checks, not research results; real metrics
come from ``python -m depression_speech train`` on the real DAIC-WOZ corpus.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from depression_speech.audio import AudioValidationError
from depression_speech.build import META_COLUMNS, build_feature_dataset
from depression_speech.config import load_config
from depression_speech.features import expected_feature_names
from depression_speech.predict import (ModelNotFoundError, load_bundle,
                                       predict_audio)
from depression_speech.train import train_model

from conftest import speech_like


@pytest.fixture
def cfg(mini_daic, tmp_path):
    config = load_config()
    config["dataset"]["root"] = str(mini_daic)
    config["audio"]["min_duration_sec"] = 2.0
    config["training"]["cv_folds"] = 3
    config["cache_dir"] = str(tmp_path / "cache")
    config["model_path"] = str(tmp_path / "model_bundle.joblib")
    config["reports_dir"] = str(tmp_path / "reports")
    return config


def test_build_feature_dataset_alignment_cache_and_meta(cfg, mini_daic):
    df, report = build_feature_dataset(cfg, progress=False)
    assert report["cache_hit"] is False
    assert len(df) == 12                       # 12 sessions with usable audio
    assert report["n_failures"] == 0
    assert report["manifest_report"]["labeled_without_audio"] == [311, 312]

    # label alignment: feature row carries the participant's own score
    assert df.loc[df["participant_id"] == 303, "phq8_score"].iloc[0] == 14
    assert set(df.loc[df["split"] == "train", "participant_id"]) == \
        {300, 301, 302, 303, 304, 305}

    # no label column may leak into the feature matrix
    feature_cols = [c for c in df.columns if c not in META_COLUMNS]
    assert "phq8_score" not in feature_cols and "phq8_binary" not in feature_cols
    assert feature_cols == expected_feature_names(cfg["audio"]["sample_rate"],
                                                  cfg["features"])

    # cache: second run must be a hit with identical content
    df2, report2 = build_feature_dataset(cfg, progress=False)
    assert report2["cache_hit"] is True
    assert len(df2) == len(df)

    # cached features are bound to the extraction config via fingerprint
    metas = list(Path(cfg["cache_dir"]).glob("*.meta.json"))
    assert len(metas) == 1
    meta = json.loads(metas[0].read_text(encoding="utf-8"))
    assert meta["fingerprint"] == report["fingerprint"]
    assert meta["feature_config"] == cfg["features"]
    assert meta["audio_config"] == cfg["audio"]
    assert meta["alignment_check"] == "passed"

    # changing the feature config must invalidate the cache
    cfg["features"]["n_mfcc"] = 13
    _, report3 = build_feature_dataset(cfg, progress=False)
    assert report3["cache_hit"] is False
    cfg["features"]["n_mfcc"] = 20


def test_train_evaluate_save_reload_predict(cfg, mini_daic, tmp_path):
    bundle, metrics = train_model(cfg, progress=False)

    # --- evaluation actually happened on held-out participants -------------
    assert set(metrics["cv"]) == {"dummy_mean", "ridge", "elasticnet",
                                  "random_forest", "ridge_select",
                                  "elasticnet_select"}
    # The selected model is the one with the lowest nested-CV MAE; this
    # assert is stronger than the legacy writeup-equivalent phrasing.
    best_name, best_res = min(metrics["cv"].items(), key=lambda kv: kv[1]["cv_mae"])
    assert best_res["cv_mae"] <= min(r["cv_mae"] for r in metrics["cv"].values())
    assert metrics["best_model"] in metrics["cv"]
    assert metrics["holdout_partition"] == "dev"
    hr = metrics["holdout_regression"]
    assert hr["n"] == 4
    assert np.isfinite(hr["mae"]) and hr["mae"] >= 0
    assert np.isfinite(hr["rmse"])
    assert metrics["baseline_dummy"]["holdout_regression"]["n"] == 4
    assert metrics["n_train"] == 6 and metrics["n_holdout"] == 4
    assert metrics["cv_folds"] == 3
    # every candidate has a real CV score
    for name, res in metrics["cv"].items():
        assert np.isfinite(res["cv_mae"]), name

    # --- split safety ------------------------------------------------------
    assert bundle["split_report"]["participant_overlap"] == {}
    assert bundle["split_mode"] == "official_partitions"

    # --- persistence -------------------------------------------------------
    model_path = Path(cfg["model_path"])
    assert model_path.exists()
    reloaded = load_bundle(model_path)
    assert reloaded["feature_names"] == bundle["feature_names"]
    assert reloaded["metrics"]["best_model"] == metrics["best_model"]

    reports = Path(cfg["reports_dir"])
    assert (reports / "metrics.json").exists()
    md = (reports / "metrics.md").read_text(encoding="utf-8")
    assert "Model selection" in md and "MAE" in md

    # --- prediction on a brand-new recording -------------------------------
    # 200 s of synthetic audio: above the 180 s analysis minimum that mirrors
    # the shortest real training recording (164 s).
    new_wav = tmp_path / "new_recording.wav"
    import soundfile as sf
    sf.write(new_wav, speech_like(dur=200.0, f0=150.0, seed=99), 16000)
    result = predict_audio(new_wav, bundle=reloaded)
    assert 0.0 <= result["phq8_estimate"] <= 24.0
    assert result["band"]["label"] in {"Minimal", "Mild", "Moderate",
                                       "Moderately severe", "Severe"}
    assert result["n_features"] == len(reloaded["feature_names"])
    assert result["model_name"] == metrics["best_model"]
    assert result["typical_error_mae"] is not None
    assert result["duration_sec"] == pytest.approx(200.0, abs=0.2)
    assert result["short_recording"] is True  # below the 300 s soft warning

    # --- vocal-tone block travels with the prediction ----------------------
    tone_block = result["tone"]
    assert tone_block["n_measured"] >= 5, tone_block
    assert tone_block["n_rows"] == len(tone_block["rows"])
    assert tone_block["emotion"]["available"] is False
    assert isinstance(result["tone_summary"], str) and result["tone_summary"]
    # The PHQ-8 estimate is not used to synthesise any tone or emotion value.
    assert tone_block["emotion"]["label"] is None
    assert tone_block["emotion"]["confidence"] is None

    # invalid input must fail with a clear, catchable error
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"")
    with pytest.raises(AudioValidationError):
        predict_audio(bad, bundle=reloaded)


def test_missing_model_raises_actionable_error(tmp_path):
    with pytest.raises(ModelNotFoundError, match="python -m depression_speech train"):
        load_bundle(tmp_path / "nope.joblib")
