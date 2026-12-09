"""Command-line interface.

    python -m depression_speech inspect      # dataset inventory + label stats
    python -m depression_speech extract      # unzip official split archives
    python -m depression_speech build        # extract features (cached)
    python -m depression_speech train        # train + evaluate + save bundle
    python -m depression_speech predict -a FILE.wav
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path


def _load_cfg(args):
    from .config import load_config
    return load_config(args.config)


def cmd_inspect(args) -> int:
    from .config import resolve_path
    from .dataset import DatasetNotFoundError, build_manifest, summarize
    cfg = _load_cfg(args)
    root = resolve_path(cfg["dataset"]["root"])
    print(f"Dataset root : {root}  (exists: {root.exists()})")
    if not root.exists():
        print(
            "\nDataset not found. Provide the DAIC-WOZ data:\n"
            "  1. extract the official zip archives (python -m depression_speech extract),\n"
            f"  2. or point dataset.root in the config at your copy.\n"
            "See README.md, section 'Dataset setup'."
        )
        return 2
    try:
        manifest, report = build_manifest(cfg)
    except DatasetNotFoundError as exc:
        print(f"ERROR: {exc}")
        return 2
    summary = summarize(manifest)
    print(json.dumps(summary, indent=2))
    print("\nValidation report")
    print(json.dumps({k: v for k, v in report.items() if k != "label_report"},
                     indent=2, default=str))
    lr = report["label_report"]
    print("\nLabel files read:")
    for entry in lr["label_files_read"]:
        print(f"  - {Path(entry['file']).name}  (split={entry['split']}, "
              f"score_column={entry['score_column']}, rows={entry['n_rows']})")
    if lr["invalid_targets"]:
        print(f"\nInvalid targets dropped: {len(lr['invalid_targets'])}")
        print(json.dumps(lr["invalid_targets"][:10], indent=2))
    if lr["skipped_files"]:
        print(f"\nSkipped CSV files: {json.dumps(lr['skipped_files'], indent=2)}")
    return 0


def cmd_extract(args) -> int:
    from .config import resolve_path
    cfg = _load_cfg(args)
    root = resolve_path(cfg["dataset"]["root"])
    if not root.exists():
        print(f"Dataset root does not exist yet: {root}")
        return 2
    zips = sorted(root.rglob("*.zip"))
    if not zips:
        print(f"No .zip archives found under {root}. Nothing to extract.")
        return 0
    failures = 0
    for archive in zips:
        target = archive.with_suffix("")
        if target.exists() and any(target.iterdir()):
            print(f"skip (already extracted): {archive.name}")
            continue
        print(f"extracting: {archive.name} -> {target.name}/")
        try:
            with zipfile.ZipFile(archive) as zf:
                zf.extractall(target)
        except (zipfile.BadZipFile, OSError) as exc:
            # One corrupt archive must not abort the remaining ones; report
            # it and let the caller decide (re-download, skip, retry).
            print(f"FAILED: {archive.name}: {exc}")
            failures += 1
            continue
        if args.delete:
            archive.unlink()
    print("Done. Now run: python -m depression_speech inspect")
    return 1 if failures else 0


def cmd_build(args) -> int:
    from .build import build_feature_dataset
    from .dataset import DatasetNotFoundError
    cfg = _load_cfg(args)
    try:
        df, report = build_feature_dataset(cfg, force=args.force,
                                           progress=not args.quiet)
    except (DatasetNotFoundError, RuntimeError) as exc:
        print(f"ERROR: {exc}")
        return 2
    print(json.dumps({k: v for k, v in report.items()
                      if k != "manifest_report"}, indent=2, default=str))
    print(f"\nFeature dataset: {len(df)} rows x "
          f"{len([c for c in df.columns if c not in df.columns[:7]])} columns")
    return 0


def cmd_train(args) -> int:
    from .dataset import DatasetNotFoundError
    from .train import NotEnoughDataError, train_model
    cfg = _load_cfg(args)
    try:
        bundle, metrics = train_model(cfg, force_rebuild=args.force,
                                      progress=not args.quiet)
    except (DatasetNotFoundError, NotEnoughDataError, RuntimeError) as exc:
        print(f"ERROR: {exc}")
        return 2
    print(f"Model saved to: {bundle['model_path']}")
    print(f"Selected model: {metrics['best_model']} "
          f"(CV MAE {metrics['cv'][metrics['best_model']]['cv_mae']:.3f})")
    hr = metrics["holdout_regression"]
    print(f"Held-out ({metrics['holdout_partition']}): MAE {hr['mae']:.3f} | "
          f"RMSE {hr['rmse']:.3f} | R2 {hr['r2'] if hr['r2'] is not None else 'n/a'} | "
          f"r {hr['pearson_r'] if hr['pearson_r'] is not None else 'n/a'}")
    br = metrics["baseline_dummy"]["holdout_regression"]
    print(f"Baseline (mean): MAE {br['mae']:.3f}")
    print("Reports: artifacts/reports/metrics.json, artifacts/reports/metrics.md")
    return 0


def cmd_predict(args) -> int:
    from .audio import AudioValidationError
    from .predict import ModelNotFoundError, load_bundle, predict_audio
    cfg = _load_cfg(args)
    try:
        bundle = load_bundle(args.model) if args.model else None
        result = predict_audio(args.audio, bundle=bundle)
    except (ModelNotFoundError, AudioValidationError) as exc:
        print(f"ERROR: {exc}")
        return 2
    result["model_path"] = args.model or cfg["model_path"]
    print(json.dumps(result, indent=2, default=str))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m depression_speech",
        description="Depression Severity Prediction from Speech Signals "
                    "(DAIC-WOZ / PHQ-8)")
    parser.add_argument("--config", default=None, help="path to config JSON")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("inspect", help="dataset inventory and label statistics")

    p_extract = sub.add_parser("extract", help="extract official dataset zips")
    p_extract.add_argument("--delete", action="store_true",
                           help="delete zip files after successful extraction")

    p_build = sub.add_parser("build", help="extract acoustic features (cached)")
    p_build.add_argument("--force", action="store_true", help="ignore cache")
    p_build.add_argument("--quiet", action="store_true")

    p_train = sub.add_parser("train", help="train, evaluate and save the model")
    p_train.add_argument("--force", action="store_true",
                         help="rebuild features before training")
    p_train.add_argument("--quiet", action="store_true")

    p_pred = sub.add_parser("predict", help="predict PHQ-8 for one audio file")
    p_pred.add_argument("-a", "--audio", required=True, help="audio file path")
    p_pred.add_argument("--model", default=None, help="model bundle path")

    args = parser.parse_args(argv)
    handlers = {
        "inspect": cmd_inspect,
        "extract": cmd_extract,
        "build": cmd_build,
        "train": cmd_train,
        "predict": cmd_predict,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
