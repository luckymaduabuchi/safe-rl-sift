#!/usr/bin/env bash
# Follow-up batch after the main study:
#   (1) ARCS v2 (`arcs2`, decaying certificate-only recalibration), 10 seeds x 60k, added to runs/main_<env>
#   (2) long runs: 4 methods x 5 seeds x 150k steps, runs/long_<env>, to check the 60k conclusions at a longer horizon
# Trains from a frozen copy of the code.  Re-runnable: finished runs are not repeated by the analysis stages.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
PY=python
WORKERS=${WORKERS:-6}
DEVICE=${DEVICE:-cuda}
SNAP=runs/followup_code_snapshot
if [ ! -d "$SNAP" ]; then mkdir -p "$SNAP" && cp -r safenav scripts "$SNAP"/; fi
mkdir -p results/main results/long

for v in gain nominal; do
    echo "=== $(date '+%F %T') arcs2 $v (10 seeds x 60k)"
    (cd "$SNAP" && $PY -m scripts.run_experiments --methods arcs2 --seeds 0 1 2 3 4 5 6 7 8 9 \
        --out "$ROOT/runs/main_$v" --workers $WORKERS -- --env-variant $v --steps 60000 --device $DEVICE)
done
for v in gain nominal; do
    echo "=== $(date '+%F %T') long runs $v (5 seeds x 150k)"
    (cd "$SNAP" && $PY -m scripts.run_experiments --methods fixed adaptive arcs sift --seeds 0 1 2 3 4 \
        --out "$ROOT/runs/long_$v" --workers $WORKERS -- --env-variant $v --steps 150000 --device $DEVICE)
done

for v in gain nominal; do
    echo "=== $(date '+%F %T') analysis $v"
    $PY -m scripts.analyze runs/main_$v --out results/main --reference adaptive > results/main/main_${v}_vs_adaptive.txt
    $PY -m scripts.analyze runs/main_$v --out results/main/vs_fixed --reference fixed > results/main/main_${v}_vs_fixed.txt
    A2=$(ls -d runs/main_$v/arcs2/seed*)
    $PY -m scripts.counterfactual $A2 --episodes 50 --out results/main/counterfactual_${v}_arcs2
    $PY -m safenav.evaluate $A2 --kinds uniform --scales 0.5 1 1.5 2 3 --episodes 50 --out results/main/main_${v}_stress_arcs2.csv
    $PY -m safenav.evaluate $A2 --kinds magnitude --scales 1.5 2 3 4 --shift-step 20 --episodes 50 \
        --out results/main/main_${v}_magnitude_arcs2.csv
    $PY -m scripts.analyze runs/long_$v --out results/long --reference fixed > results/long/long_${v}_vs_fixed.txt
    $PY -m scripts.analyze runs/long_$v --out results/long/vs_adaptive --reference adaptive > results/long/long_${v}_vs_adaptive.txt
done
$PY -m scripts.index_results
echo "=== $(date '+%F %T') follow-up done"
