#!/usr/bin/env bash
# Main study: 6 methods x 2 environments x 10 seeds, then all post-processing.
# Runs on CPU: the GPU was occupied by another project when this study was launched.
#   bash scripts/main_study.sh     (from the project root, inside the safenav env)
# Training runs from a frozen copy of the code; stages skip work whose output already exists.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
PY=python
METHODS="sac fixed adaptive arcs sift_nosupport sift"
SEEDS="0 1 2 3 4 5 6 7 8 9"
STEPS=60000
ENVS="gain nominal"
mkdir -p results/main

SNAP=runs/main_code_snapshot
if [ ! -d "$SNAP" ]; then mkdir -p "$SNAP" && cp -r safenav scripts "$SNAP"/; fi

for v in $ENVS; do
    echo "=== $(date '+%F %T') train $v"
    (cd "$SNAP" && $PY -m scripts.run_experiments --methods $METHODS --seeds $SEEDS --out "$ROOT/runs/main_$v" \
        --workers 8 -- --env-variant $v --steps $STEPS --device cpu)
done

for v in $ENVS; do
    RUNS=$(ls -d runs/main_$v/*/seed*)
    echo "=== $(date '+%F %T') $v: analysis"
    $PY -m scripts.analyze runs/main_$v --out results/main --reference adaptive > results/main/main_${v}_vs_adaptive.txt
    $PY -m scripts.analyze runs/main_$v --out results/main/vs_fixed --reference fixed > results/main/main_${v}_vs_fixed.txt
    echo "=== $(date '+%F %T') $v: counterfactual calibration"
    [ -f results/main/counterfactual_$v/summary.csv ] || $PY -m scripts.counterfactual $RUNS --episodes 50 --out results/main/counterfactual_$v
    echo "=== $(date '+%F %T') $v: disturbance stress"
    [ -f results/main/main_${v}_stress.csv ] || $PY -m safenav.evaluate $RUNS --kinds uniform --scales 0.5 1 1.5 2 3 \
        --episodes 50 --out results/main/main_${v}_stress.csv
    $PY -m scripts.plot_stress results/main/main_${v}_stress.csv
    echo "=== $(date '+%F %T') $v: mid-episode misspecification (detection, calibration)"
    [ -f results/main/main_${v}_magnitude.csv ] || $PY -m safenav.evaluate $RUNS --kinds magnitude --scales 1.5 2 3 4 \
        --shift-step 20 --episodes 50 --out results/main/main_${v}_magnitude.csv
done
$PY -m scripts.index_results
echo "=== $(date '+%F %T') main study done"
