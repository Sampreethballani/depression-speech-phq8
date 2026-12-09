"""Leakage-safe splitting tests: official partitions, fallback, overlap checks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from depression_speech.config import load_config
from depression_speech.splitting import (LeakageError, leakage_report,
                                         make_splits)


def _frame(rows):
    """rows: list of (participant_id, split, score); supports multi-row pids."""
    return pd.DataFrame({
        "participant_id": [r[0] for r in rows],
        "split": [r[1] for r in rows],
        "phq8_score": [r[2] for r in rows],
    })


def _cfg():
    return load_config()


def test_official_partitions_are_used_when_complete():
    rows = ([(p, "train", 4 + (p % 15)) for p in range(100, 110)]
            + [(p, "dev", 3 + (p % 12)) for p in range(200, 205)]
            + [(p, "test", 9) for p in range(300, 302)])
    df = _frame(rows)
    splits, mode, report = make_splits(df, _cfg())
    assert mode == "official_partitions"
    assert len(splits["train"]) == 10 and len(splits["dev"]) == 5
    assert len(splits["test"]) == 2
    assert report["participant_overlap"] == {}
    assert report["rows_per_partition"] == {"train": 10, "dev": 5, "test": 2}


def test_partitions_are_disjoint_and_deterministic():
    rows = ([(p, "train", p % 20) for p in range(100, 112)]
            + [(p, "dev", p % 9) for p in range(200, 205)])
    df = _frame(rows)
    s1, m1, r1 = make_splits(df, _cfg())
    s2, m2, r2 = make_splits(df, _cfg())
    assert m1 == m2
    for key in ("train", "dev"):
        assert np.array_equal(s1[key], s2[key])
        assert len(s1[key]) > 0
    assert len(s1["test"]) == 0  # no official test partition in this fixture
    sets = {k: set(df.loc[v, "participant_id"]) for k, v in s1.items()}
    assert sets["train"] & sets["dev"] == set()
    assert sets["train"] & sets["test"] == set()
    assert sets["dev"] & sets["test"] == set()


def test_train_only_official_carves_deterministic_holdout():
    rows = [(p, "train", p % 19) for p in range(100, 115)]  # 15 train, no dev
    df = _frame(rows)
    splits, mode, report = make_splits(df, _cfg())
    assert mode == "official_train_plus_carved_holdout"
    train_set = set(df.loc[splits["train"], "participant_id"])
    dev_set = set(df.loc[splits["dev"], "participant_id"])
    assert train_set and dev_set
    assert train_set & dev_set == set()
    assert train_set | dev_set == set(df["participant_id"])


def test_fallback_group_shuffle_when_no_official_split_files():
    rows = [(p, "all", p % 23) for p in range(400, 430)]
    df = _frame(rows)
    splits, mode, report = make_splits(df, _cfg())
    assert mode == "fallback_group_shuffle"
    sets = {k: set(df.loc[v, "participant_id"]) for k, v in splits.items()}
    assert len(sets["train"]) > len(sets["dev"])  # 70/25-ish carve
    assert not (sets["train"] & sets["dev"])
    assert not (sets["train"] & sets["test"])
    assert not (sets["dev"] & sets["test"])
    assert report["participant_overlap"] == {}


def test_multi_row_participants_never_cross_partitions():
    # same participant contributes two recordings (segments)
    rows = [(10, "train", 5), (10, "train", 5), (11, "train", 6),
            (12, "train", 7), (13, "train", 8), (14, "train", 9),
            (15, "train", 10), (16, "train", 11), (17, "dev", 4)]
    df = _frame(rows)
    splits, mode, report = make_splits(df, _cfg())
    assert mode == "official_partitions"
    assert report["multi_row_participants_in_train"] is True
    # manually constructed overlap must raise
    with pytest.raises(LeakageError, match="overlap"):
        leakage_report(df, {"train": np.array([0, 1]),
                            "dev": np.array([1, 8]),
                            "test": np.array([2])}, "broken")


def test_leakage_report_rejects_missing_targets():
    df = _frame([(1, "train", np.nan), (2, "train", 5), (3, "dev", 6)])
    with pytest.raises(LeakageError, match="target"):
        leakage_report(df, {"train": np.array([0, 1]),
                            "dev": np.array([2]),
                            "test": np.array([], dtype=int)}, "x")
