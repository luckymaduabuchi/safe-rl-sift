#!/usr/bin/env bash
# 10-seed, 300k-step persistence study. Requires a corrected frozen snapshot.
# By default it runs the gain mechanism study. Set ENV_VARIANTS="nominal gain field" to replicate
# the horizon result across all controlled dynamics regimes.
set -euo pipefail
cd "$(dirname "$0")/.."
SNAP="${1:?pass runs/neurips_20261025_corrected/code_snapshot}"
SNAP="$(cd "$SNAP" && pwd -P)"
PY="${PYTHON:-/home/vm-user/anaconda3/envs/safenav/bin/python}"
ROOT="$(pwd -P)"
TAG="$(basename "$(dirname "$SNAP")")"
test -f "$SNAP/../MANIFEST.json"
for VARIANT in ${ENV_VARIANTS:-gain}; do
  OUT="$ROOT/runs/${TAG}_long_horizon_${VARIANT}"
  RESULT="$ROOT/results/${TAG}_long_horizon_${VARIANT}"
  test ! -e "$OUT" || { echo "Refusing to overwrite $OUT" >&2; exit 3; }
  test ! -e "$RESULT" || { echo "Refusing to overwrite $RESULT" >&2; exit 3; }
  (cd "$SNAP" && "$PY" -m scripts.run_experiments --methods fixed adaptive sift_nosupport sift arcs_sift --seeds 0 1 2 3 4 5 6 7 8 9 --out "$OUT" --workers 4 -- --env-variant "$VARIANT" --steps 300000 --device cpu)
  (cd "$SNAP" && "$PY" -m scripts.analyze "$OUT" --out "$RESULT" --reference adaptive --return-threshold 15)
done
