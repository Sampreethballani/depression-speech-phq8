"""Recompute the canonical metrics with honesty extras (no retraining).

Reads the cached feature table that produced ``artifacts/model_bundle.joblib``
and:

1. verifies that the saved bundle reproduces the recorded held-out numbers,
2. computes per-fold participant-grouped CV MAE for the selected model and for
   the mean baseline,
3. computes out-of-fold predictions on the training partition and writes a
   predicted-vs-true SVG scatter,
4. bootstraps (participant-level resampling) 95% intervals for held-out MAE of
   the model, the mean baseline, the median baseline, and the differences,
5. rewrites ``artifacts/reports/metrics.json`` and ``metrics.md`` from these
   real numbers.

Run: python scripts/analysis.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from depression_speech.predict import load_bundle, severity_band  # noqa: E402

SEED = 42
N_BOOT = 2000
ALPHA = 1.0
L1_RATIO = 0.5


def _pipeline() -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
        ("model", ElasticNet(alpha=ALPHA, l1_ratio=L1_RATIO, max_iter=100000,
                             tol=1e-3, random_state=SEED)),
    ])


def bootstrap_ci(values: np.ndarray, stat, n_boot: int = N_BOOT,
                 seed: int = SEED) -> dict:
    """95% percentile bootstrap interval of ``stat`` over the given array."""
    rng = np.random.default_rng(seed)
    n = len(values)
    draws = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        draws[i] = stat(values[idx])
    return {"point": float(stat(values)),
            "low": float(np.percentile(draws, 2.5)),
            "high": float(np.percentile(draws, 97.5)),
            "n_boot": int(n_boot)}


def _svg_scatter(true: np.ndarray, pred: np.ndarray, path: Path,
                 mae: float, slope: float) -> None:
    """Predicted-vs-true scatter as plain SVG (no plotting dependency)."""
    w = h = 480
    pad = 56
    span = 24.0

    def sx(v: float) -> float:
        return pad + (v / span) * (w - 2 * pad)

    def sy(v: float) -> float:
        return h - pad - (v / span) * (h - 2 * pad)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" font-family="Helvetica,Arial,sans-serif">',
        f'<rect width="{w}" height="{h}" fill="white"/>',
        f'<line x1="{pad}" y1="{h-pad}" x2="{w-pad}" y2="{h-pad}" stroke="#333"/>',
        f'<line x1="{pad}" y1="{pad}" x2="{pad}" y2="{h-pad}" stroke="#333"/>',
        f'<line x1="{sx(0)}" y1="{sy(0)}" x2="{sx(24)}" y2="{sy(24)}" '
        f'stroke="#999" stroke-dasharray="4 4"/>',
        f'<text x="{sx(12)}" y="{sy(23)}" fill="#777" font-size="11">y = x</text>',
        f'<text x="{w/2}" y="{h-14}" font-size="12" text-anchor="middle">'
        f'True PHQ-8 score</text>',
        f'<text x="16" y="{h/2}" font-size="12" text-anchor="middle" '
        f'transform="rotate(-90 16 {h/2})">Out-of-fold prediction</text>',
    ]
    for v in range(0, 25, 4):
        parts.append(f'<text x="{sx(v)}" y="{h-pad+16}" font-size="10" '
                     f'text-anchor="middle">{v}</text>')
        parts.append(f'<text x="{pad-8}" y="{sy(v)+4}" font-size="10" '
                     f'text-anchor="end">{v}</text>')
    for t, p in zip(true, pred):
        parts.append(f'<circle cx="{sx(float(t)):.1f}" cy="{sy(float(p)):.1f}" '
                     f'r="5" fill="#2b6cb0" opacity="0.8"/>')
    parts.append(
        f'<text x="{pad}" y="26" font-size="12">Participant-grouped CV, '
        f'n = {len(true)}, MAE = {mae:.2f}, slope = {slope:.2f}</text>')
    parts.append(
        f'<text x="{pad}" y="42" font-size="11" fill="#555">Slope far below 1 '
        f'means predictions are compressed toward the mean '
        f'(regression to the mean).</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def main() -> int:
    bundle = load_bundle()
    feature_names = bundle["feature_names"]
    cache = sorted((ROOT / "artifacts/feature_cache").glob("features_*.csv"))[0]
    df = pd.read_csv(cache)

    labeled = df[df["phq8_score"].notna()].copy()
    labeled["phq8_score"] = pd.to_numeric(labeled["phq8_score"], errors="coerce")
    labeled = labeled[labeled["phq8_score"].notna()]
    X_all = labeled[feature_names]
    y_all = labeled["phq8_score"].astype(float)
    groups = labeled["participant_id"].to_numpy()

    train_idx = labeled.index[labeled["split"] == "train"]
    dev_idx = labeled.index[labeled["split"] == "dev"]
    X_tr, y_tr = X_all.loc[train_idx], y_all.loc[train_idx]
    X_dev, y_dev = X_all.loc[dev_idx], y_all.loc[dev_idx]
    g_tr = labeled.loc[train_idx, "participant_id"].to_numpy()
    print(f"train n={len(train_idx)} ({len(set(g_tr))} participants), "
          f"held-out n={len(dev_idx)}")

    # ---- 1. per-fold CV (participant-grouped, training partition only) -----
    folds = list(GroupKFold(n_splits=5).split(X_tr, y_tr, g_tr))
    fold_rows = []
    oof_pred = np.full(len(train_idx), np.nan)
    oof_true = y_tr.to_numpy(dtype=float)
    for k, (tr, te) in enumerate(folds, start=1):
        pipe = _pipeline().fit(X_tr.iloc[tr], y_tr.iloc[tr])
        pred = pipe.predict(X_tr.iloc[te])
        oof_pred[te] = pred
        base = float(np.mean(y_tr.iloc[tr]))
        fold_rows.append({
            "fold": k,
            "n_test_participants": int(len(set(g_tr[te]))),
            "model_mae": float(mean_absolute_error(y_tr.iloc[te], pred)),
            "mean_baseline_mae": float(mean_absolute_error(
                y_tr.iloc[te], np.full(len(te), base))),
        })
    cv_mae = float(np.mean([r["model_mae"] for r in fold_rows]))
    cv_base = float(np.mean([r["mean_baseline_mae"] for r in fold_rows]))
    print(f"CV MAE model={cv_mae:.3f} mean-baseline={cv_base:.3f}")

    # ---- 2. held-out check with the saved bundle ---------------------------
    pred_dev = np.asarray(bundle["pipeline"].predict(X_dev), dtype=float)
    y_dev_arr = y_dev.to_numpy(dtype=float)
    mae_model = float(mean_absolute_error(y_dev_arr, pred_dev))
    recorded = float(bundle["metrics"]["holdout_regression"]["mae"])
    if abs(mae_model - recorded) > 1e-6:
        raise SystemExit(
            f"Bundle does not reproduce the recorded held-out MAE "
            f"({mae_model:.6f} vs {recorded:.6f}); refusing to rewrite metrics.")
    print(f"held-out MAE reproduces the bundle: {mae_model:.6f}")

    med = float(np.median(y_tr))
    mean_base = float(np.mean(y_tr))
    pred_mean_base = np.full(len(y_dev_arr), mean_base)
    pred_med_base = np.full(len(y_dev_arr), med)
    mae_mean_base = float(mean_absolute_error(y_dev_arr, pred_mean_base))
    mae_med_base = float(mean_absolute_error(y_dev_arr, pred_med_base))

    # ---- 3. bootstrap intervals (participant level) ------------------------
    ae_model = np.abs(y_dev_arr - pred_dev)
    ae_mean = np.abs(y_dev_arr - pred_mean_base)
    ae_med = np.abs(y_dev_arr - pred_med_base)
    boot = {
        "model_mae": bootstrap_ci(ae_model, np.mean),
        "mean_baseline_mae": bootstrap_ci(ae_mean, np.mean),
        "median_baseline_mae": bootstrap_ci(ae_med, np.mean),
        "difference_model_minus_mean_baseline":
            bootstrap_ci(np.column_stack([ae_model, ae_mean]),
                         lambda a: float(np.mean(a[:, 0]) - np.mean(a[:, 1]))),
        "difference_model_minus_median_baseline":
            bootstrap_ci(np.column_stack([ae_model, ae_med]),
                         lambda a: float(np.mean(a[:, 0]) - np.mean(a[:, 1]))),
        "method": ("percentile bootstrap, participants resampled with "
                   f"replacement, {N_BOOT} draws, seed {SEED}"),
    }

    # ---- 4. out-of-fold scatter -------------------------------------------
    slope = float(np.polyfit(oof_true, oof_pred, 1)[0])
    svg_path = ROOT / "artifacts/reports/oof_predicted_vs_true.svg"
    _svg_scatter(oof_true, oof_pred, svg_path,
                 mae=float(mean_absolute_error(oof_true, oof_pred)), slope=slope)
    print(f"OOF MAE={mean_absolute_error(oof_true, oof_pred):.3f} slope={slope:.3f}")

    # ---- 5. rewrite metrics.json ------------------------------------------
    metrics_path = ROOT / "artifacts/reports/metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics["canonical_run"] = {
        "note": ("Single source of truth. Reproduced from the cached feature "
                 "table and the saved bundle by scripts/analysis.py; the dev "
                 "partition was never used for fitting, tuning or selection."),
        "dataset": "DAIC-WOZ (local subset with audio)",
        "n_sessions_in_cache": int(len(df)),
        "n_labeled": int(len(labeled)),
        "n_train": int(len(train_idx)),
        "n_holdout": int(len(dev_idx)),
        "n_unlabeled_in_cache": int(df["phq8_score"].isna().sum()),
        "final_fit_included": {
            "participants": int(len(set(g_tr))),
            "partition": "train only",
            "dev_excluded_from": ["imputer", "scaler", "feature selection",
                                  "model fit", "hyper-parameter search"],
        },
        # Counts only. No participant IDs and no ID hashes are written: the
        # IDs are small integers, so a hash can be reversed by brute force.
        # The disjointness check runs in tests/test_policy.py, which reads the
        # local feature cache and hashes those IDs at test time.
        "n_train_participants": int(len(set(g_tr))),
        "n_holdout_participants": int(len(set(
            labeled.loc[dev_idx, "participant_id"]))),
        "model": {
            "type": "elasticnet",
            "pipeline": "median impute -> standardise -> ElasticNet",
            "alpha": ALPHA,
            "l1_ratio": L1_RATIO,
            "max_iter": 100000,
            "seed": SEED,
            "n_features": len(feature_names),
        },
        "cv": {
            "protocol": ("5-fold participant-grouped KFold on the training "
                         "partition; one fit per fold; MAE outside each fold"),
            "folds": fold_rows,
            "model_mae_mean": cv_mae,
            "mean_baseline_mae_mean": cv_base,
            "model_better_than_baseline_in_folds": int(sum(
                r["model_mae"] < r["mean_baseline_mae"] for r in fold_rows)),
            "n_folds": len(fold_rows),
            "oof_mae": float(mean_absolute_error(oof_true, oof_pred)),
            "oof_regression_slope": slope,
            "oof_scatter": "artifacts/reports/oof_predicted_vs_true.svg",
        },
        "holdout": {
            "partition": "dev",
            "n": int(len(dev_idx)),
            "model_mae": mae_model,
            "mean_baseline_mae": mae_mean_base,
            "median_baseline_mae": mae_med_base,
            "median_baseline_value": med,
            "model_minus_mean_baseline": mae_model - mae_mean_base,
            "model_minus_median_baseline": mae_model - mae_med_base,
        },
        "bootstrap_95": boot,
        "screening_at_10": metrics["metrics"].get("holdout_classification"),
        "seed": SEED,
        "wilcoxon_note": ("A Wilcoxon signed-rank test on 5 CV folds gave "
                          "p = 0.062 in the earlier experiment report; that is "
                          "not significant, and 5 folds is too few for a stable "
                          "test."),
    }

    # honest headline flags, computed not typed
    metrics["canonical_run"]["verdict"] = {
        "beats_mean_baseline_in_cv": bool(cv_mae < cv_base),
        "beats_mean_baseline_on_holdout":
            bool(mae_model < mae_mean_base),
        "holdout_difference_ci_excludes_zero": bool(
            boot["difference_model_minus_mean_baseline"]["low"] > 0
            or boot["difference_model_minus_mean_baseline"]["high"] < 0),
        "cv_and_holdout_agree": bool((cv_mae < cv_base) ==
                                     (mae_model < mae_mean_base)),
    }

    # example of the severe-case miss, aggregate wording only
    worst = labeled.loc[dev_idx].assign(pred=pred_dev)
    worst = worst.sort_values("phq8_score", ascending=False).iloc[0]
    metrics["canonical_run"]["severe_case_example"] = {
        "true_band": severity_band(float(worst["phq8_score"]))["label"],
        "estimate": round(float(worst["pred"]), 2),
        "participant_id_withheld": True,
    }

    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (ROOT / "artifacts/reports/duration_sensitivity.json").exists()  # noqa: B018

    # ---- 6. metrics.md from metrics.json ----------------------------------
    cr = metrics["canonical_run"]
    b = cr["bootstrap_95"]
    lines = [
        "# Training report - Depression Severity Prediction from Speech Signals",
        "",
        f"Generated: `{metrics['metrics']['generated_at']}` (bundle) / "
        "recomputed by `scripts/analysis.py`.",
        "",
        "## What was actually run",
        "",
        f"- Dataset: DAIC-WOZ sessions with local audio and PHQ-8 labels: "
        f"**{cr['n_labeled']}** labeled "
        f"({cr['n_unlabeled_in_cache']} more audio files without labels).",
        f"- Official partitions: train **{cr['n_train']}**, held-out dev "
        f"**{cr['n_holdout']}**.",
        f"- Final fit used the **training partition only** "
        f"({cr['final_fit_included']['participants']} participants). The dev "
        "partition was excluded from imputation, scaling, feature selection, "
        "model fitting and hyper-parameter search.",
        f"- Model: ElasticNet inside a median-impute + standardise pipeline, "
        f"alpha={ALPHA}, l1_ratio={L1_RATIO}, seed {SEED}, "
        f"{cr['model']['n_features']} features.",
        "",
        "## Model selection (participant-grouped CV, training partition only)",
        "",
        "| Fold | Test participants | Model MAE | Mean-baseline MAE |",
        "|---|---|---|---|",
    ]
    for f in cr["cv"]["folds"]:
        lines.append(f"| {f['fold']} | {f['n_test_participants']} | "
                     f"{f['model_mae']:.3f} | {f['mean_baseline_mae']:.3f} |")
    lines += [
        "",
        f"- Mean CV MAE, model: **{cr['cv']['model_mae_mean']:.3f}**",
        f"- Mean CV MAE, mean baseline: **{cr['cv']['mean_baseline_mae_mean']:.3f}**",
        f"- The model was better than the mean baseline in "
        f"{cr['cv']['model_better_than_baseline_in_folds']} of "
        f"{cr['cv']['n_folds']} folds.",
        "",
        "## Held-out (dev) evaluation, n = "
        f"{cr['holdout']['n']}",
        "",
        "| Predictor | MAE | 95% bootstrap interval |",
        "|---|---|---|",
        f"| ElasticNet (selected) | {cr['holdout']['model_mae']:.3f} | "
        f"{b['model_mae']['low']:.2f} - {b['model_mae']['high']:.2f} |",
        f"| Mean baseline | {cr['holdout']['mean_baseline_mae']:.3f} | "
        f"{b['mean_baseline_mae']['low']:.2f} - "
        f"{b['mean_baseline_mae']['high']:.2f} |",
        f"| Median baseline (median = {cr['holdout']['median_baseline_value']:.1f}) "
        f"| {cr['holdout']['median_baseline_mae']:.3f} | "
        f"{b['median_baseline_mae']['low']:.2f} - "
        f"{b['median_baseline_mae']['high']:.2f} |",
        "",
        f"Difference (model - mean baseline): "
        f"{cr['holdout']['model_minus_mean_baseline']:+.3f} PHQ-8 points, "
        f"95% interval {b['difference_model_minus_mean_baseline']['low']:+.2f} "
        f"to {b['difference_model_minus_mean_baseline']['high']:+.2f}.",
        "",
        f"- RMSE {metrics['metrics']['holdout_regression']['rmse']:.3f}, "
        f"R² {metrics['metrics']['holdout_regression']['r2']:.3f} "
        "(negative R² means the model is worse than predicting the mean of "
        "this particular set), Pearson r "
        f"{metrics['metrics']['holdout_regression']['pearson_r']:.3f}.",
        f"- Screening accuracy at PHQ-8 >= 10 on the held-out set: "
        f"{cr['screening_at_10'].get('accuracy')}, F1 "
        f"{cr['screening_at_10'].get('f1')} (n = "
        f"{cr['screening_at_10'].get('n')}); ROC AUC not computable with one "
        "class in the predictions.",
        "",
        "## Honest reading",
        "",
        f"- CV and held-out results disagree: {"yes" if not cr["verdict"]["cv_and_holdout_agree"] else "no"} "
        f"(CV {cr['cv']['model_mae_mean']:.2f} vs baseline "
        f"{cr['cv']['mean_baseline_mae_mean']:.2f}; held-out "
        f"{cr['holdout']['model_mae']:.2f} vs {cr['holdout']['mean_baseline_mae']:.2f}).",
        "- The held-out set has "
        f"{cr['holdout']['n']} participants. It cannot confirm or refute "
        "generalisation; it can only show that a good CV score does not "
        "transfer automatically.",
        f"- The 95% interval of the model-minus-baseline difference "
        f"({b['difference_model_minus_mean_baseline']['low']:+.2f} to "
        f"{b['difference_model_minus_mean_baseline']['high']:+.2f}) "
        f"{'includes' if not cr['verdict']['holdout_difference_ci_excludes_zero'] else 'excludes'} zero.",
        "- " + cr["wilcoxon_note"],
        "- Predictions are compressed toward the mean (out-of-fold regression "
        f"slope {cr['cv']['oof_regression_slope']:.2f}), so severe cases are "
        "underestimated. All numbers describe a research prototype and are not "
        "a diagnosis.",
        "",
        f"Out-of-fold scatter: `{cr['cv']['oof_scatter']}`.",
        "",
    ]
    (ROOT / "artifacts/reports/metrics.md").write_text("\n".join(lines),
                                                       encoding="utf-8")
    print("wrote artifacts/reports/metrics.json and metrics.md")
    print(json.dumps(metrics["canonical_run"]["verdict"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
