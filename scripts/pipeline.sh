#!/usr/bin/env bash
# Full evaluation pipeline, run after the pilot training batch has finished.
#   bash scripts/pipeline.sh            (run from the project root, inside the safenav env)
# Stages are skipped when their output already exists, so the script can be re-run after an interruption.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="python"
MAIN_METHODS="sac sac_lag fixed adaptive arcs arcs_nocontraction arcs_nofallback"
MAIN_SEEDS="0 1 2 3 4 5 6 7 8 9"
MAIN_STEPS=150000
mkdir -p results

stage() { echo; echo "=== $(date '+%F %T') $*"; }

# mid-episode misspecification (shift at step 20) with kind-specific scales; one CSV per run set
detect() {  # detect <out.csv> <run dirs...>
    local out=$1; shift
    [ -f "$out" ] && return 0
    $PY -m safenav.evaluate "$@" --kinds magnitude --scales 1 1.5 2 3 4 --shift-step 20 --episodes 50 --out "$out.magnitude"
    $PY -m safenav.evaluate "$@" --kinds rate --scales 1 4 10 25 --shift-step 20 --episodes 50 --out "$out.rate"
    $PY -m safenav.evaluate "$@" --kinds gain --scales 0.5 1 1.5 2 --shift-step 20 --episodes 50 --out "$out.gain"
    $PY -c "import pandas as pd, sys; pd.concat([pd.read_csv(sys.argv[1] + k) for k in ('.magnitude', '.rate', '.gain')]).to_csv(sys.argv[1], index=False)" "$out"
    rm -f "$out.magnitude" "$out.rate" "$out.gain"
}

stage "1. pilot analysis (60k steps, 3 seeds)"
$PY -m scripts.analyze runs/pilot --out results --reference fixed > results/pilot_analysis.txt

stage "2. learning-free checks: filter verification, safety audit, scripted failure detection"
[ -f results/verify_filters.csv.done ] || { $PY -m scripts.verify_filters > results/verify_filters.txt && touch results/verify_filters.csv.done; }
[ -f results/safety_audit.done ] || { $PY -m scripts.safety_audit > results/safety_audit.txt && touch results/safety_audit.done; }
[ -f results/failure_detection.done ] || { $PY -m scripts.failure_detection > results/failure_detection.txt && touch results/failure_detection.done; }

stage "3. trained pilot policies: robustness (uniform), failure detection + calibration (mid-episode shifts)"
PILOT_RUNS=$(ls -d runs/pilot/*/seed*)
[ -f results/pilot_stress_uniform.csv ] || $PY -m safenav.evaluate $PILOT_RUNS --kinds uniform \
    --scales 0 0.5 1 1.5 2 3 --episodes 50 --out results/pilot_stress_uniform.csv
detect results/pilot_failure_detection.csv $PILOT_RUNS
$PY -m scripts.plot_stress results/pilot_stress_uniform.csv
$PY -m scripts.plot_stress results/pilot_failure_detection.csv

stage "3b. counterfactual replay of rejected actions (trained pilot policies)"
[ -f results/counterfactual/summary.csv ] || $PY -m scripts.counterfactual $PILOT_RUNS --episodes 50
$PY -m scripts.index_results

if [ "${RUN_MAIN:-0}" != "1" ]; then
    stage "stopping before the main experiment (re-run with RUN_MAIN=1 to train it)"
    exit 0
fi

stage "4. main experiment: ${MAIN_STEPS} steps x 10 seeds (GPU)"
# train from a frozen copy of the code, so edits made while the batch runs cannot leak into later runs
ROOT=$(pwd)
SNAP=runs/main/code_snapshot
mkdir -p "$SNAP" && cp -r safenav scripts "$SNAP"/
(cd "$SNAP" && $PY -m scripts.run_experiments --methods $MAIN_METHODS --seeds $MAIN_SEEDS --out "$ROOT/runs/main" \
    --workers 8 -- --steps $MAIN_STEPS --device cuda)
$PY -m scripts.analyze runs/main --out results --reference fixed > results/main_analysis.txt
$PY -m scripts.analyze runs/main --out results/vs_adaptive --reference adaptive > results/main_analysis_vs_adaptive.txt

stage "5. main policies: robustness + failure detection + calibration"
MAIN_RUNS=$(ls -d runs/main/*/seed*)
$PY -m safenav.evaluate $MAIN_RUNS --kinds uniform --scales 0 0.5 1 1.5 2 3 --episodes 50 \
    --out results/main_stress_uniform.csv
detect results/main_failure_detection.csv $MAIN_RUNS
$PY -m scripts.plot_stress results/main_stress_uniform.csv
$PY -m scripts.plot_stress results/main_failure_detection.csv
$PY -m scripts.index_results
stage "done"
