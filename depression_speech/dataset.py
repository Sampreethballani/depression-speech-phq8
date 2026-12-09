"""DAIC-WOZ dataset discovery, label loading and validation.

Expected on-disk layout (official DAIC-WOZ documentation,
https://dcapswoz.ict.usc.edu/ and its DAICWOZDepression_Documentation.pdf):

    data/daic_woz/
        300_P/300_AUDIO.wav ... 492_P/492_AUDIO.wav   (16 kHz session audio)
        train_split_Depression_AVEC2017.csv            (Participant_ID, PHQ8_Binary,
                                                        PHQ8_Score, Gender, ...)
        dev_split_Depression_AVEC2017.csv
        test_split_Depression_AVEC2017.csv             (IDs only - no PHQ-8 labels,
                                                        by design of the challenge)

The data root is configurable (``dataset.root`` in ``config/config.json``);
nothing here is hardcoded to one machine. Discovery is recursive, so the
official zips may be extracted anywhere beneath the root.

Documented validation rules
---------------------------
* Participant IDs come from folder names ``<id>_P`` or file stems
  ``<id>_AUDIO.wav`` (leading integer).
* A PHQ-8 score is valid only in the closed range 0-24. Rows with a target
  outside that range (or non-numeric) are dropped and recorded in the
  validation report - never silently altered.
* One audio file per participant is used; if several match, the
  deterministically first one is chosen and the ambiguity is reported.
* Labeled participants without audio are reported and excluded.
* Audio files without a label are kept in the manifest as *unlabeled* and
  are excluded from training/evaluation.
* The official test split normally carries no PHQ-8 scores; such rows keep
  ``phq8_score = NaN`` and split ``"test"``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

PHQ8_MIN = 0
PHQ8_MAX = 24

MANIFEST_COLUMNS = [
    "participant_id",
    "session_folder",
    "split",
    "phq8_score",
    "phq8_binary",
    "audio_path",
    "audio_bytes",
]


class DatasetNotFoundError(RuntimeError):
    """Raised when the configured dataset root does not exist / has no data."""


# --------------------------------------------------------------------------- #
# Column / file name detection
# --------------------------------------------------------------------------- #
def _norm(col: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(col).lower())


def detect_id_col(columns) -> Optional[str]:
    norm_map = {_norm(c): c for c in columns}
    for cand in ("participant_id", "participantid", "participant", "id", "interview_id"):
        if cand in norm_map:
            return norm_map[cand]
    for c in columns:
        n = _norm(c)
        if "participant" in n and "id" in n:
            return c
    return None


def detect_score_col(df: pd.DataFrame, configured: Optional[str] = None) -> Optional[str]:
    if configured and configured in df.columns:
        return configured
    norm_map = {_norm(c): c for c in df.columns}
    for cand in ("phq8_score", "phq8score", "phq_8_score", "phq8_total", "phq8sum"):
        if cand in norm_map:
            return norm_map[cand]
    # any column mentioning PHQ plus score/total
    for c in df.columns:
        n = _norm(c)
        if "phq" in n and ("score" in n or "total" in n or "sum" in n):
            return c
    # bare "PHQ8" column: accept it as a score only if values look like scores
    for c in df.columns:
        n = _norm(c)
        if n in ("phq8", "phq_8", "phq8total") and n != "phq8binary":
            vals = pd.to_numeric(df[c], errors="coerce").dropna()
            if len(vals) and vals.max() > 1 and vals.min() >= PHQ8_MIN and vals.max() <= PHQ8_MAX:
                return c
    return None


def detect_binary_col(df: pd.DataFrame, configured: Optional[str] = None) -> Optional[str]:
    if configured and configured in df.columns:
        return configured
    norm_map = {_norm(c): c for c in df.columns}
    for cand in ("phq8_binary", "phq8binary", "phq_8_binary", "phq8binarylabel", "depression"):
        if cand in norm_map:
            return norm_map[cand]
    return None


def infer_split(filename: str) -> str:
    """Map a label file name to its official partition name."""
    n = filename.lower()
    if "train" in n:
        return "train"
    if "dev" in n or "valid" in n or n.startswith("val_"):
        return "dev"
    if "test" in n:
        return "test"
    return "all"


def discover_label_files(root: Path, globs: List[str]) -> List[Path]:
    seen: set = set()
    out: List[Path] = []
    for pattern in globs:
        for p in sorted(root.rglob(pattern)):
            if not p.is_file() or p.suffix.lower() != ".csv":
                continue
            if "transcript" in p.name.lower() or p in seen:
                continue
            seen.add(p)
            out.append(p)
    return out


def discover_audio(root: Path) -> Dict[int, List[Path]]:
    """Map participant id -> audio paths (prefer ``*_AUDIO.wav``)."""
    mapping: Dict[int, List[Path]] = {}
    for p in sorted(root.rglob("*.wav")):
        if p.name.startswith("._") or p.name.startswith("~"):
            continue  # macOS resource forks
        pid: Optional[int] = None
        m = re.match(r"^(\d+)", p.stem)
        if m:
            pid = int(m.group(1))
        else:
            m2 = re.match(r"^(\d+)_P$", p.parent.name)
            if m2:
                pid = int(m2.group(1))
        if pid is None:
            continue
        mapping.setdefault(pid, []).append(p)
    for pid, paths in mapping.items():
        paths.sort(key=lambda x: (0 if x.stem.upper().endswith("_AUDIO") else 1, str(x)))
    return mapping


# --------------------------------------------------------------------------- #
# Labels
# --------------------------------------------------------------------------- #
def load_labels(dataset_cfg: dict, root: Path) -> Tuple[pd.DataFrame, dict]:
    """Load PHQ-8 labels and official partitions from the dataset's CSVs.

    Returns ``(labels_df, report)`` with columns ``participant_id,
    phq8_score, phq8_binary, split, score_source``.
    """
    globs = dataset_cfg.get("label_file_globs") or ["*split*.csv"]
    threshold = int(dataset_cfg.get("binary_threshold", 10))
    report = {
        "label_files_read": [],
        "skipped_files": [],
        "invalid_targets": [],
        "partition_conflicts": [],
    }

    partitions: Dict[int, str] = {}
    scores: Dict[int, dict] = {}
    order_index: Dict[str, int] = {"train": 0, "dev": 1, "test": 2, "all": 3}

    files = discover_label_files(root, globs)
    if not files:
        raise DatasetNotFoundError(
            f"No label CSV files matched {globs} under '{root}'. Expected files "
            "like train_split_Depression_AVEC2017.csv from the official DAIC-WOZ "
            "download (see README, 'Dataset setup')."
        )

    for path in files:
        try:
            df = pd.read_csv(path)
        except Exception as exc:
            report["skipped_files"].append({"file": str(path), "reason": f"unreadable: {exc}"})
            continue
        id_col = detect_id_col(df.columns)
        if id_col is None:
            report["skipped_files"].append(
                {"file": str(path), "reason": "no participant id column"}
            )
            continue
        split = infer_split(path.name)
        score_col = detect_score_col(df, dataset_cfg.get("target_column"))
        binary_col = detect_binary_col(df, dataset_cfg.get("binary_column"))
        report["label_files_read"].append(
            {"file": str(path), "split": split, "score_column": score_col,
             "binary_column": binary_col, "n_rows": int(len(df))}
        )

        pids = pd.to_numeric(df[id_col], errors="coerce")
        keep = pids.notna()
        for pid, raw_score, raw_bin in zip(
            pids[keep], df.loc[keep, score_col] if score_col else [None] * int(keep.sum()),
            df.loc[keep, binary_col] if binary_col else [None] * int(keep.sum()),
        ):
            pid = int(pid)
            if split in ("train", "dev", "test"):
                prev = partitions.get(pid)
                if prev is not None and prev != split:
                    report["partition_conflicts"].append(
                        {"participant_id": pid, "kept": prev, "ignored": split,
                         "file": path.name}
                    )
                else:
                    partitions[pid] = split
            # score handling
            if raw_score is None or (isinstance(raw_score, float) and np.isnan(raw_score)) or pd.isna(raw_score):
                continue
            try:
                val = float(raw_score)
            except (TypeError, ValueError):
                report["invalid_targets"].append(
                    {"participant_id": pid, "value": str(raw_score),
                     "reason": "non-numeric", "file": path.name}
                )
                continue
            if not (PHQ8_MIN <= val <= PHQ8_MAX) or not np.isfinite(val):
                report["invalid_targets"].append(
                    {"participant_id": pid, "value": val,
                     "reason": f"outside PHQ-8 range {PHQ8_MIN}-{PHQ8_MAX}",
                     "file": path.name}
                )
                continue
            if pid in scores:
                continue  # first file wins (globs are listed in priority order)
            binary_val: Optional[float]
            if raw_bin is None or pd.isna(raw_bin):
                binary_val = float(val >= threshold)
            else:
                try:
                    binary_val = float(float(raw_bin) >= 0.5)
                except (TypeError, ValueError):
                    binary_val = float(val >= threshold)
            scores[pid] = {"score": val, "binary": binary_val, "source": path.name}

    all_pids = sorted(set(partitions) | set(scores))
    rows = []
    for pid in all_pids:
        entry = scores.get(pid, {})
        score = entry.get("score", np.nan)
        binary = entry.get("binary", np.nan)
        if np.isnan(binary) and not np.isnan(score):
            binary = float(score >= threshold)
        rows.append(
            {
                "participant_id": pid,
                "phq8_score": score,
                "phq8_binary": binary,
                "split": partitions.get(pid, "all"),
                "score_source": entry.get("source"),
            }
        )
    labels = pd.DataFrame(
        rows,
        columns=["participant_id", "phq8_score", "phq8_binary", "split", "score_source"],
    )
    labels = labels.sort_values("participant_id").reset_index(drop=True)
    if labels.empty:
        raise DatasetNotFoundError(
            f"No participants could be parsed from label files under '{root}'."
        )
    return labels, report


# --------------------------------------------------------------------------- #
# Manifest (labels x audio)
# --------------------------------------------------------------------------- #
def build_manifest(cfg: dict) -> Tuple[pd.DataFrame, dict]:
    """Join labels with discovered audio files and validate the pairing."""
    from .config import resolve_path

    root = resolve_path(cfg["dataset"]["root"])
    if not root.exists():
        raise DatasetNotFoundError(
            f"Dataset root does not exist: '{root}'.\n"
            "Place the extracted DAIC-WOZ data there (folders like 300_P with "
            "300_AUDIO.wav plus the *_split_*.csv label files), or point "
            "'dataset.root' in config/config.json to your copy. See README.md "
            "section 'Dataset setup'."
        )

    labels, label_report = load_labels(cfg["dataset"], root)
    audio_map = discover_audio(root)

    label_pids = set(int(p) for p in labels["participant_id"])
    audio_pids = set(audio_map)
    labeled_without_audio = sorted(label_pids - audio_pids)
    audio_without_label = sorted(audio_pids - label_pids)

    labels_idx = labels.set_index("participant_id")
    rows = []
    multi_audio: List[dict] = []
    unreadable: List[dict] = []

    for pid in sorted(label_pids | audio_pids):
        paths = audio_map.get(pid, [])
        if not paths:
            continue  # recorded in labeled_without_audio
        chosen = paths[0]
        if len(paths) > 1:
            multi_audio.append(
                {"participant_id": pid, "files": [str(p) for p in paths],
                 "chosen": str(chosen)}
            )
        if not chosen.exists() or chosen.stat().st_size == 0:
            unreadable.append({"participant_id": pid, "file": str(chosen),
                               "reason": "missing or empty file"})
            continue
        if pid in labels_idx.index:
            lab = labels_idx.loc[pid]
            score, binary, split = lab["phq8_score"], lab["phq8_binary"], lab["split"]
        else:
            score, binary, split = np.nan, np.nan, "unlabeled"
        rows.append(
            {
                "participant_id": pid,
                "session_folder": chosen.parent.name,
                "split": split,
                "phq8_score": score,
                "phq8_binary": binary,
                "audio_path": str(chosen),
                "audio_bytes": int(chosen.stat().st_size),
            }
        )

    manifest = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    if manifest.empty:
        raise DatasetNotFoundError(
            f"Found label files but no session audio (*.wav) under '{root}'. "
            "Extract the DAIC-WOZ split zips into the dataset root."
        )

    report = {
        "dataset_root": str(root),
        "n_sessions": int(len(manifest)),
        "n_labeled": int(manifest["phq8_score"].notna().sum()),
        "n_unlabeled_audio": len(audio_without_label),
        "labeled_without_audio": labeled_without_audio,
        "audio_without_label_ids": audio_without_label[:50],
        "multi_audio_participants": multi_audio,
        "unreadable_audio": unreadable,
        "label_report": label_report,
    }
    return manifest, report


# --------------------------------------------------------------------------- #
# Summary
# --------------------------------------------------------------------------- #
BAND_LABELS = ["0-4 minimal", "5-9 mild", "10-14 moderate",
               "15-19 moderately severe", "20-24 severe"]


def summarize(manifest: pd.DataFrame) -> dict:
    """Actual dataset statistics: counts, split sizes, target distribution."""
    labeled = manifest[manifest["phq8_score"].notna()]
    scores = pd.to_numeric(labeled["phq8_score"], errors="coerce").dropna()
    bands = pd.cut(
        scores,
        bins=[-0.5, 4.5, 9.5, 14.5, 19.5, 24.5],
        labels=BAND_LABELS,
    ).value_counts(sort=False)
    split_counts = {
        str(k): int(v) for k, v in manifest["split"].value_counts().sort_index().items()
    }
    summary = {
        "n_sessions": int(len(manifest)),
        "n_labeled_sessions": int(len(scores)),
        "n_unlabeled_sessions": int(manifest["phq8_score"].isna().sum()),
        "sessions_per_split": split_counts,
        "target": {
            "name": "PHQ-8 total score",
            "min": int(scores.min()) if len(scores) else None,
            "max": int(scores.max()) if len(scores) else None,
            "mean": float(scores.mean()) if len(scores) else None,
            "std": float(scores.std(ddof=1)) if len(scores) > 1 else None,
            "median": float(scores.median()) if len(scores) else None,
            "distribution": {str(k): int(v) for k, v in bands.items()},
        },
    }
    return summary
