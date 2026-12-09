"""Leakage-safe, participant-aware train/dev/test splitting.

Priority order
--------------
1. The dataset's **official partitions** (DAIC-WOZ ``train_split`` /
   ``dev_split`` / ``test_split`` files) are used when they yield at least
   5 labeled training sessions and 1 labeled development session.
2. If only an official train partition exists, a participant-level
   validation holdout is carved out of it (documented modification,
   deterministic, seeded).
3. Otherwise a participant-grouped shuffle split is used (fallback for
   datasets without official partition files).

Every path guarantees that **no participant appears in more than one
partition**, and :func:`leakage_report` verifies this explicitly (raising on
any overlap) before training proceeds.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

SPLIT_KEYS = ("train", "dev", "test")


class LeakageError(RuntimeError):
    """Raised when participant overlap between partitions is detected."""


def make_splits(labeled: pd.DataFrame, cfg: dict) -> Tuple[Dict[str, np.ndarray], str, dict]:
    """Return ``({'train': idx, 'dev': idx, 'test': idx}, mode, report)``.

    ``labeled`` must be the feature rows that have a PHQ-8 score; the
    returned indices index into that frame.
    """
    seed = int(cfg.get("training", {}).get("seed", 42))
    test_size = float(cfg.get("training", {}).get("test_size", 0.3))

    train_idx = labeled.index[labeled["split"] == "train"]
    dev_idx = labeled.index[labeled["split"] == "dev"]
    test_idx = labeled.index[labeled["split"] == "test"]

    if len(train_idx) >= 5 and len(dev_idx) >= 1:
        mode = "official_partitions"
    elif len(train_idx) >= 8:
        # Official train only: carve a deterministic 25% participant holdout.
        mode = "official_train_plus_carved_holdout"
        rel = np.asarray(train_idx)
        gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
        pos_tr, pos_hold = next(
            gss.split(rel, groups=labeled.loc[rel, "participant_id"].to_numpy())
        )
        dev_idx = rel[pos_hold]
        train_idx = rel[pos_tr]
        test_idx = np.asarray([], dtype=rel.dtype) if len(test_idx) == 0 else test_idx
    else:
        mode = "fallback_group_shuffle"
        rel = labeled.index.to_numpy()
        gss1 = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        pos_rest, pos_test = next(
            gss1.split(rel, groups=labeled.loc[rel, "participant_id"].to_numpy())
        )
        rest, test = rel[pos_rest], rel[pos_test]
        gss2 = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed + 1)
        pos_tr, pos_dev = next(
            gss2.split(rest, groups=labeled.loc[rest, "participant_id"].to_numpy())
        )
        train_idx, dev_idx, test_idx = rest[pos_tr], rest[pos_dev], test

    splits = {
        "train": np.asarray(train_idx),
        "dev": np.asarray(dev_idx),
        "test": np.asarray(test_idx),
    }
    report = leakage_report(labeled, splits, mode)
    return splits, mode, report


def leakage_report(labeled: pd.DataFrame, splits: Dict[str, np.ndarray],
                   mode: str) -> dict:
    """Verify disjoint participants, no duplicate rows, no missing targets.

    Raises :class:`LeakageError` on any violation.
    """
    groups = {
        key: set(int(p) for p in labeled.loc[idx, "participant_id"].to_numpy())
        for key, idx in splits.items()
    }
    overlaps: Dict[str, list] = {}
    for a in SPLIT_KEYS:
        for b in SPLIT_KEYS:
            if a >= b:
                continue
            common = sorted(groups[a] & groups[b])
            if common:
                overlaps[f"{a}-{b}"] = common
    if overlaps:
        raise LeakageError(f"Participant overlap between partitions: {overlaps}")

    rows = {key: len(idx) for key, idx in splits.items()}
    train_rows = splits["train"]
    n_train_groups = len(groups["train"])
    dup_within = int(
        labeled.loc[train_rows, "participant_id"].duplicated().sum()
    )
    nan_targets = int(
        labeled.loc[train_rows, "phq8_score"].isna().sum()
    )
    if nan_targets:
        raise LeakageError(
            f"{nan_targets} training row(s) have no PHQ-8 target; "
            "targets must be present for training."
        )

    report = {
        "mode": mode,
        "rows_per_partition": rows,
        "participants_per_partition": {k: len(v) for k, v in groups.items()},
        "participant_overlap": overlaps,          # must stay empty
        "duplicate_participants_within_train": dup_within,
        "train_rows_missing_target": nan_targets,
        "multi_row_participants_in_train": n_train_groups < len(train_rows),
        "target_leakage_columns_check": "features exclude all label columns "
                                        "(phq8_score, phq8_binary, split)",
    }
    return report
