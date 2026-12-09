"""Dataset loading, label alignment, validation rules and summary tests."""

from __future__ import annotations

import pandas as pd

from depression_speech.config import load_config
from depression_speech.dataset import (build_manifest, discover_audio,
                                       load_labels, summarize)


def _cfg(root):
    cfg = load_config()
    cfg["dataset"]["root"] = str(root)
    return cfg


def test_label_files_and_columns_detected(mini_daic):
    labels, report = load_labels(_cfg(mini_daic)["dataset"], mini_daic)
    read = {entry["split"]: entry for entry in report["label_files_read"]}
    assert set(read) == {"train", "dev", "test"}
    assert read["train"]["score_column"] == "PHQ8_Score"
    assert read["dev"]["binary_column"] == "PHQ8_Binary"
    # official test file carries IDs only - by design no score column
    assert read["test"]["score_column"] is None
    # 7 train ids (incl. 311) + 5 dev ids (incl. 313) + 2 test ids
    assert len(labels) == 14
    assert (labels["split"] == "train").sum() == 7
    assert (labels["split"] == "dev").sum() == 5
    assert (labels["split"] == "test").sum() == 2


def test_invalid_target_is_dropped_and_reported(mini_daic):
    labels, report = load_labels(_cfg(mini_daic)["dataset"], mini_daic)
    invalid = report["invalid_targets"]
    assert any(entry["participant_id"] == 313 and entry["value"] == 30
               for entry in invalid)
    # participant 313 keeps no fabricated score
    row313 = labels[labels["participant_id"] == 313].iloc[0]
    assert pd.isna(row313["phq8_score"])
    assert row313["split"] == "dev"
    # all retained scores are inside the PHQ-8 range
    scores = labels["phq8_score"].dropna()
    assert scores.between(0, 24).all()


def test_scores_align_with_participants(mini_daic):
    labels, _ = load_labels(_cfg(mini_daic)["dataset"], mini_daic)
    mapping = dict(zip(labels["participant_id"], labels["phq8_score"]))
    assert mapping[300] == 2
    assert mapping[303] == 14
    assert mapping[309] == 17
    assert pd.isna(mapping[310])          # official test file: no label
    # binary column read from the file, not recomputed arbitrarily
    binary = dict(zip(labels["participant_id"], labels["phq8_binary"]))
    assert binary[300] == 0.0 and binary[305] == 1.0


def test_manifest_pairs_audio_with_correct_labels(mini_daic):
    cfg = _cfg(mini_daic)
    manifest, report = build_manifest(cfg)
    assert report["n_sessions"] == 12
    assert report["n_labeled"] == 10
    # labeled but no audio: official test id 312 and label-only id 311
    assert report["labeled_without_audio"] == [311, 312]
    row = manifest[manifest["participant_id"] == 303].iloc[0]
    assert row["phq8_score"] == 14
    assert row["split"] == "train"
    assert row["audio_path"].endswith("303_AUDIO.wav")
    assert row["audio_bytes"] > 0
    # unlabeled audio stays unlabeled (no invented targets)
    for pid in (310, 313):
        sub = manifest[manifest["participant_id"] == pid]
        assert len(sub) == 1 and pd.isna(sub.iloc[0]["phq8_score"])
    # every audio path exists
    from pathlib import Path
    assert all(Path(p).exists() for p in manifest["audio_path"])


def test_session_folder_naming_discovery(mini_daic):
    audio = discover_audio(mini_daic)
    assert set(audio) >= set(range(300, 311)) | {313}
    assert audio[300][0].name == "300_AUDIO.wav"


def test_summary_reports_actual_counts_and_distribution(mini_daic):
    manifest, _ = build_manifest(_cfg(mini_daic))
    summary = summarize(manifest)
    assert summary["n_sessions"] == 12
    assert summary["n_labeled_sessions"] == 10
    assert summary["n_unlabeled_sessions"] == 2
    assert summary["sessions_per_split"] == {"dev": 5, "test": 1, "train": 6}
    target = summary["target"]
    assert target["min"] == 2 and target["max"] == 23
    # band counts for scores [2,6,11,14,19,23,3,8,12,17]
    dist = target["distribution"]
    assert dist["0-4 minimal"] == 2
    assert dist["5-9 mild"] == 2
    assert dist["10-14 moderate"] == 3
    assert dist["15-19 moderately severe"] == 2
    assert dist["20-24 severe"] == 1


def test_missing_dataset_root_raises_actionable_error(tmp_path):
    from depression_speech.dataset import DatasetNotFoundError
    cfg = _cfg(tmp_path / "does_not_exist")
    try:
        build_manifest(cfg)
    except DatasetNotFoundError as exc:
        assert "dataset.root" in str(exc) or "DAIC-WOZ" in str(exc)
    else:
        raise AssertionError("DatasetNotFoundError not raised")
