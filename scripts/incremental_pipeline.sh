#!/usr/bin/env bash
# Wave-based DAIC-WOZ ingestion for disk-constrained machines.
#
# The full labeled corpus is ~63 GiB of audio, far more than the 10 GiB
# available on this VM. This script processes it in small waves:
#   download up to 3 participant zips (~1.6 GB) -> extract ->
#   build features (per-session cache in artifacts/feature_cache/sessions)
#   -> delete the audio of every session whose features are cached.
# Only the tiny per-session feature caches accumulate, so the whole corpus
# fits. The script is idempotent: re-running skips sessions that already
# have a feature cache and resumes partial downloads.
#
# The LAST wave keeps its audio on disk so that the final `train` run has
# a live manifest; delete it manually after training.
#
# Usage: bash scripts/incremental_pipeline.sh   (from the project root)
set -u

ROOT="data/daic_woz"
PY=".venv/bin/python"
export DEST="$ROOT"            # used by scripts/download_daic.sh --one
BUDGET=1600000000              # max bytes of zips per wave
SIZES="$ROOT/_sizes.txt"

log() { echo "[$(date '+%H:%M:%S')] $*"; }

if [ ! -f "$SIZES" ]; then
  echo "missing $SIZES"; exit 2
fi

# Plan waves: ordered ids grouped by cumulative zip size (max 3 per wave).
$PY - "$ROOT" "$BUDGET" <<'PY' > "$ROOT/_waves.txt"
import sys
root, budget = sys.argv[1], int(sys.argv[2])
sizes = {}
for line in open(f"{root}/_sizes.txt"):
    parts = line.split()
    if len(parts) == 2 and int(parts[1]) > 0:
        sizes[parts[0]] = int(parts[1])
order = [l.strip() for l in open(f"{root}/_needed_ids_ordered.txt") if l.strip()]
waves, cur, curb = [], [], 0
for pid in order:
    if pid not in sizes:
        continue
    sz = sizes[pid]
    if cur and (curb + sz > budget or len(cur) >= 3):
        waves.append(cur); cur, curb = [], 0
    cur.append((pid, sz)); curb += sz
if cur:
    waves.append(cur)
for w in waves:
    print(" ".join(f"{p}:{s}" for p, s in w))
PY

total=$(wc -l < "$ROOT/_waves.txt")
log "planned $total waves"

n=0
failed_dl=0
while read -r wave; do
  n=$((n + 1))
  ids=""; skip=1
  for tok in $wave; do
    pid="${tok%%:*}"
    ids="$ids $pid"
    [ -f "artifacts/feature_cache/sessions/$pid.json" ] || skip=0
  done
  if [ "$skip" = 1 ]; then
    log "wave $n/$total: all cached, skip ($ids)"
    continue
  fi

  log "wave $n/$total: downloading:$ids"
  for tok in $wave; do echo "${tok%%:*} ${tok##*:}"; done \
    | xargs -n2 -P3 bash scripts/download_daic.sh --one

  # Drop any zip that does not match its expected size (failed download):
  # `extract` must never eat a truncated archive.
  for tok in $wave; do
    pid="${tok%%:*}"; sz="${tok##*:}"
    f="$ROOT/${pid}_P.zip"
    if [ -f "$f" ] && [ "$(stat -c%s "$f")" != "$sz" ]; then
      log "dropping truncated zip $pid (have $(stat -c%s "$f"), want $sz)"
      rm -f "$f"
    fi
  done

  $PY -m depression_speech extract --delete || log "extract step reported errors (wave $n)"

  log "wave $n/$total: building features"
  if $PY -m depression_speech build --quiet > "$ROOT/_wave_build.log" 2>&1; then
    log "wave $n/$total: build ok"
  else
    log "wave $n/$total: BUILD FAILED (see $ROOT/_wave_build.log)"
  fi

  # Free the disk: delete audio only for sessions whose features are cached.
  for tok in $wave; do
    pid="${tok%%:*}"
    if [ -f "artifacts/feature_cache/sessions/$pid.json" ]; then
      rm -rf "$ROOT/${pid}_P" "$ROOT/${pid}_P.zip"
    else
      log "keeping audio for $pid (features not cached yet - will retry)"
    fi
  done

  if [ "$n" = "$total" ]; then
    log "final wave: keeping its audio on disk for the final training run"
    continue
  fi
  avail=$(df -B1 --output=avail / | tail -1 | tr -d ' ')
  log "wave $n/$total done; disk free: $((avail / 1048576)) MB"
done < "$ROOT/_waves.txt"

n_cached=$(ls artifacts/feature_cache/sessions/ 2>/dev/null | wc -l)
log "ALL WAVES PROCESSED: $n_cached/$total sessions feature-cached"
