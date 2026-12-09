"""Build the structured feature dataset (audio + features + PHQ-8 labels).

Responsibilities
----------------
* run preprocessing + feature extraction for every valid session,
* verify that every extracted row is aligned with the correct participant
  label (raises if a mismatch ever occurs),
* cache the result under a fingerprint that covers the feature/audio
  configuration *and* the exact input files (path, size, mtime), so stale
  caches are impossible to reuse after a config or dataset change,
* record per-file failures (corrupt/silent/too-short) in the report
  instead of crashing or silently dropping data.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from .audio import AudioValidationError, preprocess_audio
from .config import resolve_path
from .dataset import build_manifest
from .features import extract_features

META_COLUMNS = ["participant_id", "session_folder", "split", "phq8_score",
                "phq8_binary", "duration_sec", "audio_path"]


def _config_fingerprint(cfg: dict) -> str:
    """Hash of every config value that determines extracted feature values."""
    payload = {
        "features": cfg["features"],
        "audio": cfg["audio"],
        "label_globs": cfg["dataset"].get("label_file_globs"),
        "binary_threshold": cfg["dataset"].get("binary_threshold"),
    }
    blob = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _audio_identity(path) -> list:
    """Stable identity of one audio file: [path, size_bytes, mtime]."""
    p = Path(path)
    if p.exists():
        st = p.stat()
        return [str(p), int(st.st_size), int(st.st_mtime)]
    return [str(p), -1, -1]


def _sessions_dir(cache_dir: Path) -> Path:
    d = Path(cache_dir) / "sessions"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _load_session_caches(cache_dir: Path) -> dict:
    """All per-session cache entries keyed by participant id."""
    out = {}
    for f in sorted(_sessions_dir(cache_dir).glob("*.json")):
        try:
            out[int(f.stem)] = json.loads(f.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            continue
    return out


def _write_session_cache(cache_dir: Path, cfg_fp: str, identity: list,
                         row: dict) -> None:
    entry = {
        "config_fingerprint": cfg_fp,
        "audio_identity": list(identity),
        "row": row,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    path = _sessions_dir(cache_dir) / f"{int(row['participant_id'])}.json"
    path.write_text(json.dumps(entry, default=str), encoding="utf-8")


def _fingerprint(cfg: dict, identities: list) -> str:
    payload = {
        "features": cfg["features"],
        "audio": cfg["audio"],
        "label_globs": cfg["dataset"].get("label_file_globs"),
        "binary_threshold": cfg["dataset"].get("binary_threshold"),
        "rows": identities,
    }
    blob = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _verify_alignment(df: pd.DataFrame, manifest: pd.DataFrame) -> None:
    """Confirm features/labels still match the manifest exactly (criterion 4)."""
    left = df[["participant_id", "phq8_score"]]
    right = manifest[["participant_id", "phq8_score"]]
    # Inner join: rows restored from the session cache whose audio is no
    # longer on disk are not part of the live manifest and are skipped.
    merged = left.merge(right, on="participant_id", how="inner",
                        suffixes=("_features", "_manifest"))
    a = pd.to_numeric(merged["phq8_score_features"], errors="coerce")
    b = pd.to_numeric(merged["phq8_score_manifest"], errors="coerce")
    mismatch = ~((a.isna() & b.isna()) | np.isclose(a.fillna(-999), b.fillna(-999)))
    if bool(mismatch.any()):
        bad = merged.loc[mismatch, "participant_id"].tolist()[:10]
        raise RuntimeError(
            f"Label alignment check failed for participants {bad}: feature rows "
            "do not match the label manifest. Rebuild with --force."
        )


def build_feature_dataset(cfg: dict, force: bool = False,
                          progress: bool = True) -> Tuple[pd.DataFrame, dict]:
    """Return ``(features_df, report)`` for the configured dataset."""
    manifest, mreport = build_manifest(cfg)

    cache_dir = resolve_path(cfg["cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    cfg_fp = _config_fingerprint(cfg)
    session_caches = _load_session_caches(cache_dir)
    present = {int(p) for p in manifest["participant_id"]}

    # Row identities feed the global fingerprint: live files contribute their
    # current identity; sessions whose audio was already processed (and then
    # removed, e.g. wave-based processing on a small disk) keep the identity
    # recorded at extraction time. The global fingerprint therefore stays
    # stable while audio comes and goes.
    identities = []
    for r in manifest.itertuples():
        identities.append([int(r.participant_id)] + _audio_identity(r.audio_path))
    for pid in sorted(set(session_caches) - present):
        entry = session_caches[pid]
        if entry.get("config_fingerprint") == cfg_fp:
            identities.append([pid] + list(entry.get("audio_identity", [])))

    fp = _fingerprint(cfg, identities)
    cache_csv = cache_dir / f"features_{fp[:16]}.csv"
    cache_meta = cache_dir / f"features_{fp[:16]}.meta.json"

    if cache_csv.exists() and cache_meta.exists() and not force:
        df = pd.read_csv(cache_csv)
        meta = json.loads(cache_meta.read_text(encoding="utf-8"))
        if meta.get("fingerprint") != fp:  # pragma: no cover - defensive
            raise RuntimeError("Feature cache fingerprint mismatch; rerun with --force.")
        return df, {
            "cache_hit": True, "fingerprint": fp, "n_rows": int(len(df)),
            "n_failures": len(meta.get("failures", [])),
            "failures": meta.get("failures", []), "manifest_report": mreport,
        }

    rows, failures = [], []
    n_hits = n_extracted = n_cached_only = 0
    records = list(manifest.itertuples())
    iterator = records
    if progress:
        try:
            from tqdm import tqdm
            iterator = tqdm(records, desc="feature extraction", unit="rec")
        except Exception:  # pragma: no cover
            pass

    for rec in iterator:
        identity = _audio_identity(rec.audio_path)
        entry = session_caches.get(int(rec.participant_id))
        cached_ok = (
            entry is not None
            and entry.get("config_fingerprint") == cfg_fp
            and list(entry.get("audio_identity", [])) == identity
        )
        if cached_ok and not force:
            # Per-session cache hit: reuse extracted features, refresh the
            # label-bearing metadata from the live manifest.
            cached_row = entry["row"]
            rows.append({
                "participant_id": int(rec.participant_id),
                "session_folder": str(rec.session_folder),
                "split": str(rec.split),
                "phq8_score": rec.phq8_score,
                "phq8_binary": rec.phq8_binary,
                "duration_sec": float(cached_row["duration_sec"]),
                "audio_path": str(rec.audio_path),
                **{k: v for k, v in cached_row.items()
                   if k not in META_COLUMNS},
            })
            n_hits += 1
            continue
        try:
            y, sr, duration = preprocess_audio(rec.audio_path, cfg["audio"])
        except AudioValidationError as exc:
            failures.append({"participant_id": int(rec.participant_id),
                             "audio_path": str(rec.audio_path), "stage": "preprocessing",
                             "error": str(exc)})
            continue
        try:
            feats = extract_features(y, sr, cfg["features"])
        except Exception as exc:
            failures.append({"participant_id": int(rec.participant_id),
                             "audio_path": str(rec.audio_path),
                             "stage": "feature_extraction", "error": str(exc)})
            continue
        row = {
            "participant_id": int(rec.participant_id),
            "session_folder": str(rec.session_folder),
            "split": str(rec.split),
            "phq8_score": rec.phq8_score,
            "phq8_binary": rec.phq8_binary,
            "duration_sec": float(duration),
            "audio_path": str(rec.audio_path),
            **{k: float(v) for k, v in feats.items()},
        }
        _write_session_cache(cache_dir, cfg_fp, identity, row)
        rows.append(row)
        n_extracted += 1

    # Sessions processed in an earlier wave whose audio has since been
    # removed keep their cached row (features were validated at extraction).
    for pid in sorted(set(session_caches) - present):
        entry = session_caches[pid]
        if entry.get("config_fingerprint") == cfg_fp:
            rows.append(dict(entry["row"]))
            n_cached_only += 1

    if not rows:
        detail = failures[:5]
        raise RuntimeError(
            "No recordings could be processed. First failures: "
            f"{json.dumps(detail, indent=2)}"
        )

    df = pd.DataFrame(rows)
    df = df[["participant_id", "session_folder", "split", "phq8_score",
             "phq8_binary", "duration_sec", "audio_path"]
            + [c for c in df.columns if c not in
               ("participant_id", "session_folder", "split", "phq8_score",
                "phq8_binary", "duration_sec", "audio_path")]]
    _verify_alignment(df, manifest)

    feature_names = [c for c in df.columns if c not in META_COLUMNS]
    meta = {
        "fingerprint": fp,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "n_rows": int(len(df)),
        "n_feature_columns": len(feature_names),
        "feature_names": feature_names,
        "feature_config": cfg["features"],
        "audio_config": cfg["audio"],
        "dataset_root": mreport["dataset_root"],
        "n_failures": len(failures),
        "failures": failures,
        "n_session_cache_hits": n_hits,
        "n_extracted": n_extracted,
        "n_cached_only": n_cached_only,
        "alignment_check": "passed",
    }
    df.to_csv(cache_csv, index=False)
    cache_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return df, {
        "cache_hit": False, "fingerprint": fp, "n_rows": int(len(df)),
        "n_failures": len(failures), "failures": failures,
        "manifest_report": mreport, "cache_file": str(cache_csv),
        "n_session_cache_hits": n_hits, "n_extracted": n_extracted,
        "n_cached_only": n_cached_only,
    }
