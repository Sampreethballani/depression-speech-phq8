#!/usr/bin/env bash
# Resumable downloader for the 142 labeled DAIC-WOZ participant zips
# (train + dev splits). Idempotent: complete files are verified by size and
# skipped, partial files resume with `curl -C -`. If the process is killed
# (session restart, reboot), just run this script again - it picks up where
# it left off.
#
# Usage:   bash scripts/download_daic.sh   (DEST overrides the target dir)
# Requires: $DEST/_sizes.txt with lines "<participant_id> <bytes>"
set -u

DEST="${DEST:-data/daic_woz}"
BASE="https://dcapswoz.ict.usc.edu/wwwdaicwoz"
SIZES="$DEST/_sizes.txt"
RESULTS="$DEST/_download_results.txt"

size_of() { stat -c%s "$1" 2>/dev/null || echo 0; }

fetch_one() {
  id="$1"; want="$2"
  out="$DEST/${id}_P.zip"
  [ "$(size_of "$out")" = "$want" ] && { echo "skip $id (complete)"; return 0; }
  for t in 1 2 3 4 5; do
    curl -sL -C - --connect-timeout 20 --max-time 2400 \
      --retry 2 --retry-delay 4 \
      -o "$out" "$BASE/${id}_P.zip" || true
    [ "$(size_of "$out")" = "$want" ] && { echo "ok $id"; return 0; }
    sleep 3
  done
  echo "FAILED $id (have $(size_of "$out") want $want)"
}

export DEST BASE SIZES
export -f fetch_one size_of

if [ "${1:-}" = "--one" ]; then
  fetch_one "$2" "$3"
  exit $?
fi

if [ ! -f "$SIZES" ]; then
  echo "missing $SIZES (expected lines '<participant_id> <bytes>')"
  exit 2
fi

echo "downloading 142 zips into $DEST (4 parallel connections) ..."
awk '$2 > 0 {print $1, $2}' "$SIZES" \
  | xargs -n2 -P4 bash "$0" --one \
  | tee "$RESULTS"

done_n=$(grep -c '^ok $\|^skip ' "$RESULTS" 2>/dev/null || echo 0)
fail_n=$(grep -c '^FAILED' "$RESULTS" 2>/dev/null || echo 0)
echo "finished: $done_n ok/skip, $fail_n failed"
if [ "$fail_n" -gt 0 ]; then
  echo "re-run this script to retry failures (complete files are skipped)."
fi
