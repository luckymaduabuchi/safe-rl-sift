#!/usr/bin/env bash
# Queue for the third batch; waits on result files (not process names) so it cannot match itself.
#   (1) after E7 has written all 15 models: E4 recoverability
#   (2) after the follow-up batch has finished: SAC-Lagrangian v4 pilot + ARCS-SIFT main runs
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
PY=python

until [ "$(ls results/e7/runs/*/seed*/model.pt 2>/dev/null | wc -l)" -ge 15 ]; do sleep 120; done
echo "=== $(date '+%F %T') E4 recoverability"
[ -f results/e4/e4.csv ] || $PY -m scripts.e4_recoverability --workers 4 > results/e4_run.log 2>&1

until grep -q "follow-up done" results/followup.log 2>/dev/null; do sleep 120; done
SNAP=runs/batch3_code_snapshot
if [ ! -d "$SNAP" ]; then mkdir -p "$SNAP" && cp -r safenav scripts "$SNAP"/; fi
echo "=== $(date '+%F %T') SAC-Lagrangian v4 pilot (PID multiplier + 5-member UCB cost critic), nominal, 3 seeds"
(cd "$SNAP" && $PY -m scripts.run_experiments --methods sac_lag --seeds 0 1 2 --out "$ROOT/runs/saclag_v4" \
    --workers 8 -- --lagrangian-mode pid --cost-ensemble 5 --cost-target ucb --device cuda)
for v in gain nominal; do
    echo "=== $(date '+%F %T') ARCS-SIFT $v, 10 seeds x 60k"
    (cd "$SNAP" && $PY -m scripts.run_experiments --methods arcs_sift --seeds 0 1 2 3 4 5 6 7 8 9 \
        --out "$ROOT/runs/main_$v" --workers 8 -- --env-variant $v --steps 60000 --device cuda)
done
echo "=== $(date '+%F %T') batch 3 done"
