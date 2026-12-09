"""Model training, selection, evaluation and artifact persistence.

* Candidates: mean baseline (dummy), Ridge, ElasticNet, Random Forest.
* Data-dependent preprocessing (median imputation, standardisation) lives
  **inside** each sklearn pipeline, so it is fitted on the training
  partition only.
* Hyper-parameters are selected with participant-grouped K-fold CV on the
  training partition (MAE); the development partition is used once, for the
  final held-out evaluation of the selected model. The official test split
  is used for final evaluation only when it carries PHQ-8 labels.
* Everything written to ``artifacts/`` comes from a real run of this
  module - no metric is ever fabricated or hand-written.
"""

from __future__ import annotations

import json
import time
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .build import META_COLUMNS, build_feature_dataset
from .config import resolve_path
from .features import expected_feature_names
from .splitting import make_splits

import joblib

SEED_DEFAULT = 42
# Number of features kept by the ``*_select`` pipelines; chosen by nested CV
# (experiments/model_search.py), not on the held-out partition.
SELECT_K = 25


class NotEnoughDataError(RuntimeError):
    """Raised when too little labeled data exists to train/evaluate."""


# --------------------------------------------------------------------------- #
# Candidates
# --------------------------------------------------------------------------- #
def _imputer() -> SimpleImputer:
    # Median is estimated on the training partition only (inside the pipeline).
    # keep_empty_features guarantees a stable column count end-to-end.
    return SimpleImputer(strategy="median", keep_empty_features=True)


def candidate_models(seed: int = SEED_DEFAULT) -> Dict[str, Pipeline]:
    """Candidates compared with participant-grouped CV.

    ``*_select`` pipelines add a univariate feature filter **inside** the
    pipeline, so the filter is refitted on every training fold and never sees
    the held-out rows. ``SELECT_K`` comes from the nested-CV study in
    ``experiments/model_search.py`` (see docs/EXPERIMENTS.md): with ~50
    training sessions and 209 features, keeping 25 features was consistently
    better than using all of them.
    """
    return {
        "dummy_mean": Pipeline([("impute", _imputer()),
                                ("model", DummyRegressor(strategy="mean"))]),
        "ridge": Pipeline([("impute", _imputer()), ("scale", StandardScaler()),
                           ("model", Ridge())]),
        "elasticnet": Pipeline([("impute", _imputer()), ("scale", StandardScaler()),
                                ("model", ElasticNet(max_iter=100000, tol=1e-3,
                                                     random_state=seed))]),
        "random_forest": Pipeline([("impute", _imputer()),
                                   ("model", RandomForestRegressor(
                                       n_estimators=300, random_state=seed))]),
        "ridge_select": Pipeline([("impute", _imputer()),
                                  ("scale", StandardScaler()),
                                  ("select", SelectKBest(f_regression, k=SELECT_K)),
                                  ("model", Ridge())]),
        "elasticnet_select": Pipeline([("impute", _imputer()),
                                       ("scale", StandardScaler()),
                                       ("select", SelectKBest(f_regression, k=SELECT_K)),
                                       ("model", ElasticNet(max_iter=100000, tol=1e-3,
                                                            random_state=seed))]),
    }


PARAM_GRIDS: Dict[str, list] = {
    "dummy_mean": [{}],
    "ridge": [{"model__alpha": [0.3, 1.0, 3.0, 10.0, 30.0, 100.0]}],
    "elasticnet": [{"model__alpha": [0.01, 0.03, 0.1, 0.3, 1.0],
                    "model__l1_ratio": [0.1, 0.5, 0.9]}],
    "random_forest": [{"model__max_features": ["sqrt", 0.5],
                       "model__min_samples_leaf": [1, 3, 6]}],
    "ridge_select": [{"model__alpha": [10.0, 30.0, 100.0, 300.0, 1000.0]}],
    "elasticnet_select": [{"model__alpha": [0.1, 0.3, 1.0],
                           "model__l1_ratio": [0.5, 0.9]}],
}


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def regression_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    n = int(y_true.size)
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 and n >= 2 else None
    if n >= 2 and np.std(y_true) > 0 and np.std(y_pred) > 0:
        pearson = float(np.corrcoef(y_true, y_pred)[0, 1])
    else:
        pearson = None
    return {"n": n, "mae": mae, "rmse": rmse, "r2": r2, "pearson_r": pearson}


def classification_metrics(y_true, y_score, threshold: int = 10) -> dict:
    """Screening view at PHQ-8 >= threshold (derived from the same scores)."""
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                                 f1_score, roc_auc_score)
    y_true = np.asarray(y_true, dtype=float)
    y_score = np.asarray(y_score, dtype=float)
    yt = y_true >= threshold
    yp = y_score >= threshold
    out = {"threshold": int(threshold), "n": int(yt.size)}
    if len(np.unique(yt)) < 2:
        out["available"] = False
        out["reason"] = "only one class present in the held-out partition"
        return out
    out["available"] = True
    out["accuracy"] = float(accuracy_score(yt, yp))
    out["balanced_accuracy"] = float(balanced_accuracy_score(yt, yp))
    out["f1"] = float(f1_score(yt, yp, zero_division=0))
    out["roc_auc"] = float(roc_auc_score(yt, y_score)) if len(np.unique(yp)) > 1 else None
    return out


def nested_cv_mae(pipe: Pipeline, grid: dict, X: pd.DataFrame, y: pd.Series,
                  groups: np.ndarray, n_folds: int) -> float:
    """Unbiased MAE estimate: tuning inside the folds, scoring outside them.

    Plain ``GridSearchCV`` reports the score of the *best* configuration on
    the same folds that chose it, which flatters models with more capacity.
    Here the hyper-parameters are chosen on inner folds only and the winning
    configuration is scored on participants it has never seen, so candidates
    can be compared fairly. This is the same protocol used by
    ``experiments/model_search.py``.
    """
    outer = list(GroupKFold(n_splits=n_folds).split(X, y, groups))
    fold_scores = []
    for tr, te in outer:
        n_inner = max(2, min(3, len(np.unique(groups[tr]))))
        inner = list(GroupKFold(n_splits=n_inner).split(
            X.iloc[tr], y.iloc[tr], groups[tr]))
        search = GridSearchCV(pipe, grid, cv=inner,
                              scoring="neg_mean_absolute_error", n_jobs=1)
        search.fit(X.iloc[tr], y.iloc[tr])
        fold_scores.append(mean_absolute_error(y.iloc[te], search.predict(X.iloc[te])))
    return float(np.mean(fold_scores))


def _importance(est: Pipeline, cols: List[str], top: int = 25) -> List[dict]:
    model = est.named_steps.get("model")
    if hasattr(model, "feature_importances_"):
        vals = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        vals = np.abs(np.asarray(model.coef_, dtype=float).ravel())
    else:
        return []
    order = np.argsort(vals)[::-1][:top]
    return [{"feature": cols[i], "weight": float(vals[i])} for i in order]


def _library_versions() -> Dict[str, str]:
    out = {}
    for pkg in ("numpy", "scipy", "pandas", "librosa", "scikit-learn",
                "joblib", "soundfile"):
        try:
            out[pkg] = importlib_metadata.version(pkg)
        except Exception:
            out[pkg] = "unknown"
    return out


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train_model(cfg: dict, force_rebuild: bool = False,
                progress: bool = True) -> Tuple[dict, dict]:
    """Train, select, evaluate and persist the model bundle.

    Returns ``(bundle, metrics)``. Raises NotEnoughDataError with an
    actionable message when the dataset is absent or too small.
    """
    try:
        df, build_report = build_feature_dataset(cfg, force=force_rebuild,
                                                 progress=progress)
    except RuntimeError as exc:
        message = str(exc)
        if "No recordings could be processed" in message:
            raise NotEnoughDataError(message) from exc
        raise

    labeled = df[df["phq8_score"].notna()].copy()
    labeled["phq8_score"] = pd.to_numeric(labeled["phq8_score"], errors="coerce")
    labeled = labeled[labeled["phq8_score"].notna()]
    if len(labeled) < 8:
        raise NotEnoughDataError(
            f"Only {len(labeled)} labeled session(s) found - need at least 8 to "
            "train and evaluate. Check that the DAIC-WOZ audio and the "
            "PHQ-8 label CSVs are present under the configured dataset root "
            "(see README.md, 'Dataset setup')."
        )

    splits, split_mode, split_report = make_splits(labeled, cfg)

    feature_cols = expected_feature_names(int(cfg["audio"]["sample_rate"]),
                                          cfg["features"])
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise RuntimeError(
            f"Feature cache is missing {len(missing)} columns "
            f"(e.g. {missing[:3]}); it was built with a different config. "
            "Re-run: python -m depression_speech build --force"
        )
    extra = [c for c in df.columns if c not in feature_cols and c not in META_COLUMNS]
    if extra:
        raise RuntimeError(f"Unexpected non-feature columns in dataset: {extra}")

    X_all = labeled[feature_cols]
    y_all = labeled["phq8_score"].astype(float)
    train_idx, dev_idx, test_idx = splits["train"], splits["dev"], splits["test"]

    X_train, y_train = X_all.loc[train_idx], y_all.loc[train_idx]
    groups_train = labeled.loc[train_idx, "participant_id"].to_numpy()
    n_groups = len(np.unique(groups_train))
    n_folds = max(2, min(int(cfg["training"].get("cv_folds", 5)), n_groups,
                         len(train_idx) - 1))
    folds = list(GroupKFold(n_splits=n_folds).split(X_train, y_train, groups_train))

    seed = int(cfg["training"].get("seed", SEED_DEFAULT))
    results: Dict[str, dict] = {}
    fitted: Dict[str, Pipeline] = {}
    for name, pipe in candidate_models(seed).items():
        # Selection score: tuning inside the folds, scoring outside them.
        nested = nested_cv_mae(
            pipe, PARAM_GRIDS[name], X_train, y_train, groups_train, n_folds=n_folds
        )
        grid = GridSearchCV(
            pipe,
            param_grid=PARAM_GRIDS[name],
            cv=folds,
            scoring="neg_mean_absolute_error",
            n_jobs=1,
            refit=True,
        )
        grid.fit(X_train, y_train)
        results[name] = {
            "cv_mae": nested,
            "refit_cv_mae": float(-grid.best_score_),
            "best_params": {k: (v if not isinstance(v, (np.floating, np.integer))
                                else float(v))
                            for k, v in grid.best_params_.items()},
        }
        fitted[name] = grid.best_estimator_

    best_name = min(results, key=lambda n: results[n]["cv_mae"])
    best = fitted[best_name]
    baseline = fitted["dummy_mean"]

    if len(dev_idx):
        holdout_name = "dev"
        holdout_idx = dev_idx
    elif len(test_idx):
        holdout_name = "test"
        holdout_idx = test_idx
    else:
        raise NotEnoughDataError(
            "No labeled held-out partition available for final evaluation "
            "(need a dev split with PHQ-8 labels, or labels for the test split)."
        )
    X_hold, y_hold = X_all.loc[holdout_idx], y_all.loc[holdout_idx]
    pred_best = best.predict(X_hold)
    pred_base = baseline.predict(X_hold)
    threshold = int(cfg["dataset"].get("binary_threshold", 10))

    metrics = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "best_model": best_name,
        "cv_folds": int(n_folds),
        "cv": results,
        "holdout_partition": holdout_name,
        "holdout_regression": regression_metrics(y_hold, pred_best),
        "holdout_classification": classification_metrics(y_hold, pred_best, threshold),
        "baseline_dummy": {
            "cv_mae": results["dummy_mean"]["cv_mae"],
            "holdout_regression": regression_metrics(y_hold, pred_base),
        },
        "n_train": int(len(train_idx)),
        "n_holdout": int(len(holdout_idx)),
        "n_participants_used": int(len(labeled)),
        "target": "PHQ-8 total score (0-24)",
    }

    bundle = {
        "pipeline": best,
        "feature_names": feature_cols,
        "feature_config": cfg["features"],
        "audio_config": cfg["audio"],
        "target": {"name": "PHQ-8 total score", "min": 0, "max": 24,
                   "binary_threshold": threshold},
        "metrics": metrics,
        "split_mode": split_mode,
        "split_report": split_report,
        "dataset": {
            "name": cfg["dataset"]["name"],
            "root": build_report["manifest_report"]["dataset_root"],
            "n_sessions_processed": int(len(df)),
            "n_labeled_sessions": int(len(labeled)),
            "n_failures": int(build_report.get("n_failures", 0)),
            "feature_fingerprint": build_report.get("fingerprint"),
        },
        "importance": _importance(best, feature_cols),
        "trained_at": metrics["generated_at"],
        "library_versions": _library_versions(),
        "disclaimer": "Research/education prototype. Estimates derived from "
                      "speech are not a diagnosis of depression.",
    }

    model_path = resolve_path(cfg["model_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)

    reports_dir = resolve_path(cfg["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    payload = {k: v for k, v in bundle.items() if k != "pipeline"}
    (reports_dir / "metrics.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8")
    (reports_dir / "metrics.md").write_text(_metrics_markdown(bundle),
                                            encoding="utf-8")
    bundle["model_path"] = str(model_path)
    return bundle, metrics


def _metrics_markdown(bundle: dict) -> str:
    m = bundle["metrics"]
    lines = [
        "# Training report - Depression Severity Prediction from Speech Signals",
        "",
        f"- Generated: `{m['generated_at']}`",
        f"- Dataset: **{bundle['dataset']['name']}** "
        f"({bundle['dataset']['root']})",
        f"- Sessions processed: {bundle['dataset']['n_sessions_processed']} "
        f"(labeled: {m['n_participants_used']}, failures: "
        f"{bundle['dataset']['n_failures']})",
        f"- Split mode: `{bundle['split_mode']}` "
        f"(train {m['n_train']} / holdout {m['n_holdout']})",
        f"- Selected model: **{m['best_model']}** "
        f"({m['cv_folds']}-fold participant-grouped CV)",
        f"- Target: {m['target']}",
        "",
        "## Model selection (participant-grouped CV, MAE)",
        "",
        "| Model | Nested CV MAE | Refit CV MAE | Best params |",
        "|---|---|---|---|",
    ]
    for name, res in sorted(m["cv"].items(), key=lambda kv: kv[1]["cv_mae"]):
        refit = res.get("refit_cv_mae")
        lines.append(f"| {name} | {res['cv_mae']:.3f} | "
                     f"{('%.3f' % refit) if refit is not None else 'n/a'} | "
                     f"`{res['best_params']}` |")
    hr = m["holdout_regression"]
    br = m["baseline_dummy"]["holdout_regression"]
    lines += [
        "",
        f"## Held-out evaluation ({m['holdout_partition']} partition)",
        "",
        "| Model | MAE | RMSE | R2 | Pearson r |",
        "|---|---|---|---|---|",
        f"| {m['best_model']} (selected) | {hr['mae']:.3f} | {hr['rmse']:.3f} | "
        f"{_fmt(hr['r2'])} | {_fmt(hr['pearson_r'])} |",
        f"| dummy mean (baseline) | {br['mae']:.3f} | {br['rmse']:.3f} | "
        f"{_fmt(br['r2'])} | {_fmt(br['pearson_r'])} |",
        "",
    ]
    cls = m.get("holdout_classification")
    if cls and cls.get("available"):
        lines += [
            f"## Screening view (PHQ-8 >= {cls['threshold']})",
            "",
            f"- accuracy {cls['accuracy']:.3f}, balanced accuracy "
            f"{cls['balanced_accuracy']:.3f}, F1 {cls['f1']:.3f}, "
            f"ROC AUC {_fmt(cls.get('roc_auc'))} (n={cls['n']})",
            "",
        ]
    elif cls:
        lines += ["## Screening view", "",
                  f"- not computable: {cls.get('reason')}", ""]
    lines += [
        "> All numbers above were computed by `python -m depression_speech train`",
        "> from the actual dataset; none are illustrative.",
        "",
    ]
    return "\n".join(lines)


def _fmt(value) -> str:
    if value is None:
        return "n/a"
    try:
        if not np.isfinite(value):
            return "n/a"
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return "n/a"
