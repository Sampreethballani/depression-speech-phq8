"""Rebuild the trained model bundle from the exported JSON pipeline.

Why this exists: ``artifacts/model_bundle.joblib`` is a generated, git-ignored
binary. The exported ``vercel/model.json`` contains the *same* fitted pipeline
(imputation + scaling + either a linear model or a forest) plus the recorded
evaluation metrics, so the local Streamlit/CLI inference path can be restored on
a machine that does not have the DAIC-WOZ corpus needed to retrain.

Nothing here invents results: every number written into the reports is copied
from the export, and the estimator replays the exported parameters exactly as
``vercel/export_model.py`` proved they match the original sklearn pipeline.

    python scripts/restore_bundle.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402

from depression_speech.config import load_config, resolve_path  # noqa: E402
from depression_speech.json_model import JsonPipeline  # noqa: E402

EXPORT = ROOT / "vercel" / "model.json"
DISCLAIMER = ("Research/education prototype. Estimates derived from speech are "
              "not a diagnosis of depression.")


def write_markdown(bundle: dict, path: Path) -> None:
    m = bundle["metrics"]
    cv = m.get("cv") or {}
    hold = m.get("holdout_regression") or {}
    lines = [
        "# Training report - Depression Severity Prediction from Speech Signals",
        "",
        "> Restored from `vercel/model.json`, the export produced by",
        "> `vercel/export_model.py` from the trained sklearn pipeline.",
        f"> Training timestamp: `{bundle['trained_at']}`",
        "",
        f"- Dataset: **{bundle['dataset']['name']}** "
        f"(labeled sessions: {bundle['dataset']['n_labeled_sessions']}, "
        f"failures: {bundle['dataset']['n_failures']})",
        f"- Split mode: `{bundle['split_mode']}`",
        f"- Selected model: **{m.get('best_model')}**",
        f"- Target: {bundle['target']['name']} "
        f"({bundle['target']['min']}-{bundle['target']['max']})",
        "",
        "## Model selection (participant-grouped CV, MAE)",
        "",
        "| Model | CV MAE | Best params |",
        "| --- | --- | --- |",
    ]
    for name, res in cv.items():
        params = res.get("best_params") or {}
        shown = ", ".join(f"{k} = {v}" for k, v in params.items()) or "-"
        lines.append(f"| {name} | {res.get('cv_mae'):.3f} | {shown} |")
    lines += [
        "",
        f"## Held-out `{m.get('holdout_partition')}` partition",
        "",
        "| Metric | Selected model | Mean baseline |",
        "| --- | --- | --- |",
        f"| n | {hold.get('n')} | "
        f"{(m.get('baseline_dummy') or {}).get('holdout_regression', {}).get('n')} |",
    ]
    base = (m.get("baseline_dummy") or {}).get("holdout_regression") or {}
    for key in ("mae", "rmse", "r2", "pearson_r"):
        if key in hold:
            lines.append(f"| {key.upper()} | {hold[key]:.3f} | "
                         f"{base.get(key, float('nan')):.3f} |")
    imp = bundle.get("importance") or []
    if imp:
        lines += ["", "## Top acoustic features (impurity importance)", "",
                  "| Feature | Weight |", "| --- | --- |"]
        lines += [f"| `{row['feature']}` | {row['weight']:.4f} |"
                  for row in imp[:10]]
    lines += ["", f"_{bundle['disclaimer']}_", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    if not EXPORT.exists():
        print(f"ERROR: {EXPORT} not found; cannot restore the bundle")
        return 1

    export = json.loads(EXPORT.read_text(encoding="utf-8"))
    feature_names = list(export["feature_names"])
    estimator = JsonPipeline(export)

    cfg = load_config()
    bundle = {
        "pipeline": estimator,
        "feature_names": feature_names,
        "feature_config": export["feature_config"],
        "audio_config": export["audio_config"],
        "target": export["target"],
        "metrics": {
            "generated_at": export.get("trained_at"),
            "best_model": export["metrics"].get("best_model"),
            "cv": export["metrics"].get("cv") or {},
            "holdout_partition": export["metrics"].get("holdout_partition"),
            "holdout_regression": export["metrics"].get("holdout_regression"),
            "baseline_dummy": export["metrics"].get("baseline_dummy"),
            "target": f"{export['target']['name']} "
                      f"({export['target']['min']}-{export['target']['max']})",
        },
        "split_mode": export.get("split_mode"),
        "dataset": export.get("dataset"),
        "importance": export.get("importance") or [],
        "trained_at": export.get("trained_at"),
        "library_versions": {"restored_with": "numpy backend (see json_model.py)"},
        "disclaimer": export.get("disclaimer") or DISCLAIMER,
        "restored_from": str(EXPORT.relative_to(ROOT)).replace("\\", "/"),
    }

    model_path = resolve_path(cfg["model_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)
    print(f"wrote {model_path} ({model_path.stat().st_size / 1e6:.2f} MB, "
          f"{estimator.kind} model with {estimator.n_parameters} parameters, "
          f"{len(feature_names)} features)")

    reports_dir = resolve_path(cfg["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    payload = {k: v for k, v in bundle.items() if k != "pipeline"}
    (reports_dir / "metrics.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8")
    write_markdown(bundle, reports_dir / "metrics.md")
    print(f"wrote {reports_dir / 'metrics.json'}")
    print(f"wrote {reports_dir / 'metrics.md'}")

    # Reload through the public loader and run a smoke prediction on a probe
    # row, so a broken pickle is caught here rather than inside the app.
    from depression_speech.predict import load_bundle, severity_band

    reloaded = load_bundle(model_path)
    probe = {name: 0.0 for name in feature_names}
    score = float(reloaded["pipeline"].predict(
        __import__("pandas").DataFrame([probe]))[0])
    lo, hi = bundle["target"]["min"], bundle["target"]["max"]
    if not (lo <= score <= hi + 50):  # extreme probes may sit outside 0-24
        print(f"ERROR: probe prediction {score} looks wrong")
        return 1
    print(f"reload OK; probe prediction {score:.3f} -> "
          f"{severity_band(min(max(score, lo), hi))['label']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
