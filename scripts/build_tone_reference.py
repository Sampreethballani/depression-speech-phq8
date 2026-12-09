#!/usr/bin/env python
"""Build a vocal-tone reference from locally available recordings.

This script processes recordings with the same audio + feature pipeline used by
the main project, then aggregates the relevant acoustic measures into reference
percentiles. The output is written to ``artifacts/reports/tone_reference.json``.

It does **not** create fake recordings or fake reference values. If no usable
recordings are available, it writes a small honest placeholder so the rest of
the app can still load the file without crashing, and it tells you how many
recordings were actually used.

Run from the project root:

    python scripts/build_tone_reference.py

Requirements
------------
* The project dependencies installed (librosa, numpy, scipy, pandas, joblib).
* Audio files to process, pointed at via ``--inputs``.

The reference is only as meaningful as the recordings it is built from. For the
DAIC-WOZ project, it is intended to be built from the same corpus the model was
trained on, when that data is available locally. It is a descriptive reference
for tone wording, not a clinical norm.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from depression_speech.audio import AudioValidationError, preprocess_audio
from depression_speech.config import load_config, resolve_path
from depression_speech.features import extract_features
from depression_speech.tone import build_reference, write_reference


def collect_inputs(paths: list[Path]) -> list[Path]:
    """Expand directories into audio files, keeping unique sorted paths."""
    out: list[Path] = []
    seen: set[Path] = set()
    for p in paths:
        if not p.exists():
            print(f"skip missing: {p}", file=sys.stderr)
            continue
        if p.is_dir():
            for f in sorted(p.rglob("*.wav")):
                if f.name.startswith("._") or f.name.startswith("~"):
                    continue
                if f not in seen:
                    seen.add(f)
                    out.append(f)
        elif p.suffix.lower() in {".wav", ".flac", ".ogg", ".mp3"}:
            if p not in seen:
                seen.add(p)
                out.append(p)
        else:
            print(f"skip unsupported: {p}", file=sys.stderr)
    out.sort()
    return out


def one_recordings_measurements(path: Path, audio_cfg: dict,
                                feature_cfg: dict) -> dict:
    """Return a dict of tone-relevant measurements for one file.

    The dict uses the same keys expected by ``tone.build_reference``.
    """
    y, sr, duration = preprocess_audio(path, audio_cfg)
    feats = extract_features(y, sr, feature_cfg)
    row = dict(feats)
    row["duration_sec"] = float(duration)
    return row


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Build a vocal-tone reference from real recordings.")
    ap.add_argument(
        "--inputs", nargs="+", type=Path, default=[],
        help="Audio files or directories to process (wav/flac/ogg/mp3).")
    ap.add_argument(
        "--corpus", default="local_recordings",
        help="Label for the reference corpus (used in the output metadata).")
    ap.add_argument(
        "--output", type=Path, default=None,
        help="Where to write tone_reference.json (default: from config).")
    ap.add_argument(
        "--force", action="store_true",
        help="Re-process inputs even if a manifest already exists.")
    args = ap.parse_args(argv)

    cfg = load_config()
    audio_cfg = cfg["audio"]
    feature_cfg = cfg["features"]
    if args.output is None:
        output = resolve_path(cfg["reports_dir"]) / "tone_reference.json"
    else:
        output = args.output

    inputs = collect_inputs(args.inputs)
    if not inputs:
        print("No usable audio inputs found. Writing an honest empty placeholder.")
        reference = build_reference([], corpus=args.corpus or "unknown")
        write_reference(output, reference)
        print(f"Wrote {output}")
        print(
            "Note: with no recordings, the reference contains no comparative "
            "data. The app will still work; it will just avoid comparative "
            "tone wording."
        )
        return 0

    print(f"Found {len(inputs)} audio inputs.")
    rows: list[dict] = []
    failures: list[dict] = []
    processed = 0

    for path in inputs:
        try:
            row = one_recordings_measurements(path, audio_cfg, feature_cfg)
        except AudioValidationError as exc:
            failures.append({"path": str(path), "stage": "audio", "error": str(exc)})
            continue
        except Exception as exc:
            failures.append({"path": str(path), "stage": "extraction", "error": str(exc)})
            continue
        rows.append(row)
        processed += 1
        print(f"ok: {path.name}  ({row.get('duration_sec', '?')} s)")

    if not rows:
        print("No recordings could be processed; writing an honest empty placeholder.")
        reference = build_reference([], corpus=args.corpus or "unknown")
        write_reference(output, reference)
        print(f"Wrote {output}")
        return 0

    reference = build_reference(rows, corpus=args.corpus or "unknown")
    reference["failures"] = failures
    reference["inputs_attempted"] = len(inputs)
    reference["inputs_processed"] = processed
    write_reference(output, reference)

    print(f"\nWrote reference to {output}")
    print(f"Processed {processed} recordings; {len(failures)} failed.")
    print(f"Measures covered: {reference['n_measures']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
