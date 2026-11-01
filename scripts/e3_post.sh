#!/usr/bin/env bash
# E3 post-processing (run from the project root inside the safenav env, after E3 training).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=python
for v in gain field; do
    echo "=== $(date '+%F %T') E3 $v: training analysis"
    $PY -m scripts.analyze runs/e3_$v --out results/e3 --reference adaptive > results/e3/e3_${v}_analysis.txt
    RUNS=$(ls -d runs/e3_$v/*/seed*)
    echo "=== $(date '+%F %T') E3 $v: counterfactual calibration (executed vs rejected, each filter's own predictor)"
    $PY -m scripts.counterfactual $RUNS --episodes 50 --out results/e3/counterfactual_$v
    echo "=== $(date '+%F %T') E3 $v: disturbance robustness"
    $PY -m safenav.evaluate $RUNS --kinds uniform --scales 0.5 1 1.5 2 3 --episodes 50 --out results/e3/e3_${v}_stress.csv
    $PY -m scripts.plot_stress results/e3/e3_${v}_stress.csv
done
$PY -m scripts.index_results
echo "=== $(date '+%F %T') E3 post-processing done"
