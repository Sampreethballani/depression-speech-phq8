"""Configuration loading.

All settings live in ``config/config.json``. Relative paths are resolved
against the project root (the directory that contains this package), so the
commands work no matter which directory they are run from.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "config.json"

# Optional environment override for the dataset location (e.g. a licensed
# corpus kept on another drive). The repository config stays relative, so the
# deployed app never depends on an absolute local path.
DATASET_ROOT_ENV = "DEPRESSION_DATASET_ROOT"

DEFAULTS: dict = {
    "dataset": {
        "name": "DAIC-WOZ",
        "root": "data/daic_woz",
        "id_column": "Participant_ID",
        "target_column": "PHQ8_Score",
        "binary_column": "PHQ8_Binary",
        "binary_threshold": 10,
        "label_file_globs": [
            "train_split_Depression_AVEC2017.csv",
            "dev_split_Depression_AVEC2017.csv",
            "test_split_Depression_AVEC2017.csv",
            "full_train_split_Depression_AVEC2017.csv",
            "full_test_split.csv",
            "complete_Depression_AVEC2017.csv",
            "*split*.csv",
            "*label*.csv",
        ],
    },
    "audio": {
        "sample_rate": 16000,
        "min_duration_sec": 10.0,
        "max_duration_sec": None,
        "silence_db": -60.0,
    },
    "features": {
        "n_mfcc": 20,
        "n_fft": 512,
        "hop_length": 256,
        "n_mels": 40,
        "fmin": 60.0,
        "fmax": 400.0,
        "pitch_hop_length": 512,
        "min_pause_sec": 0.25,
    },
    "training": {"seed": 42, "cv_folds": 5, "test_size": 0.3},
    "artifacts_dir": "artifacts",
    "cache_dir": "artifacts/feature_cache",
    "model_path": "artifacts/model_bundle.joblib",
    "reports_dir": "artifacts/reports",
}


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: Optional[str | Path] = None) -> dict:
    """Return the merged configuration (defaults + JSON file if present)."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    cfg = copy.deepcopy(DEFAULTS)
    if cfg_path.exists():
        with open(cfg_path, "r", encoding="utf-8") as fh:
            user_cfg = json.load(fh)
        if not isinstance(user_cfg, dict):
            raise ValueError(f"Config file must contain a JSON object: {cfg_path}")
        cfg = _deep_merge(cfg, user_cfg)
    elif path is not None:
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    env_root = os.environ.get(DATASET_ROOT_ENV)
    if env_root:
        cfg["dataset"]["root"] = env_root
    return cfg


def resolve_path(path: str | Path) -> Path:
    """Resolve a possibly-relative path against the project root."""
    p = Path(path).expanduser()
    if p.is_absolute():
        return p
    return (PROJECT_ROOT / p).resolve()
