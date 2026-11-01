#!/usr/bin/env bash
# Frozen-code NeurIPS scale-up protocol. Run from the repository root.
# Usage: bash scripts/neurips_scaleup.sh {e1|safetygym|baselines|all} [snapshot directory]
#
# This is intentionally a long-running batch job (10 seeds, 3 external tasks).
# It never overwrites a completed run directory; select a new TAG to repeat it.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd -P)"
STAGE="${1:-all}"
SNAP="${2:-$ROOT/runs/neurips_20261024_protocol/code_snapshot}"
# The experiment modules execute from inside SNAP; canonicalise before that directory change so
# manifest and output paths cannot accidentally be interpreted relative to the snapshot itself.
SNAP="$(cd "$SNAP" && pwd -P)"
PY="${PYTHON:-/home/vm-user/anaconda3/envs/safenav/bin/python}"
TAG="$(basename "$(dirname "$SNAP")")"
SEEDS="0 1 2 3 4 5 6 7 8 9"
TASKS="SafetyPointGoal1-v0 SafetyPointGoal2-v0 SafetyCarGoal1-v0"

if [ ! -f "$SNAP/../MANIFEST.json" ]; then
  echo "Frozen snapshot not found or missing MANIFEST.json beside: $SNAP" >&2
  echo "Create it first: $PY -m scripts.freeze_release --tag $TAG" >&2
  exit 2
fi
if [ ! -x "$PY" ]; then
  echo "Python executable not found: $PY" >&2
  exit 2
fi
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/safenav-mpl}"
mkdir -p "$MPLCONFIGDIR"

require_new() {
  if [ -e "$1" ]; then
    echo "Refusing to overwrite existing batch artifact: $1" >&2
    exit 3
  fi
}

run_e1() {
  local policy="$ROOT/runs/${TAG}_e1_policy"
  local out="$ROOT/results/${TAG}_e1"
  require_new "$policy"
  require_new "$out"
  (cd "$SNAP" && "$PY" -m scripts.record_experiment_metadata --manifest "$SNAP/../MANIFEST.json" --out "$out/metadata.json")
  (cd "$SNAP" && "$PY" -m scripts.run_experiments --methods sac --seeds 0 --out "$policy" --workers 1 -- --env-variant nominal --steps 60000 --device cpu)
  (cd "$SNAP" && "$PY" -m scripts.shield_calibration --policy-run "$policy/sac/seed0" --envs nominal field gain --seeds $SEEDS --n-train 15000 --n-test 6000 --workers 4 --out "$out")
  (cd "$SNAP" && "$PY" -m scripts.e1_analyze --dir "$out")
  (cd "$SNAP" && "$PY" -m scripts.calibration_stats --input "$out/e1_gaps_per_seed.csv" --out "$out" --prefix e1 --group env model bound shield)
  (cd "$SNAP" && "$PY" -m scripts.e1_theory_check --dir "$out")
  (cd "$SNAP" && "$PY" -m scripts.e1_ensemble --dir "$out" --workers 4)
  (cd "$SNAP" && "$PY" -m scripts.e1_sensitivity --dir "$out")
  (cd "$SNAP" && "$PY" -m scripts.matched_action_coverage --dir "$out")
}

run_safetygym() {
  local out="$ROOT/results/${TAG}_safetygym"
  require_new "$out"
  require_new "$ROOT/results/${TAG}_e1_sg"
  (cd "$SNAP" && "$PY" -m scripts.record_experiment_metadata --manifest "$SNAP/../MANIFEST.json" --out "$out/metadata.json")
  # Train the identical unshielded SAC reference for each task/seed, then the three filters
  # with the same 40k-decision budget and the same identification procedure.
  (cd "$SNAP" && "$PY" -m scripts.sg_predictive --tasks $TASKS --methods sac --seeds $SEEDS --decisions 40000 --workers 4 --out "$out")
  for task in $TASKS; do
    for backup in brake coast; do
      (cd "$SNAP" && "$PY" -m scripts.psf_closed_loop_errors --task "$task" --backup "$backup" --samples 600 --out "$out")
    done
  done
  (cd "$SNAP" && "$PY" -m scripts.sg_predictive --tasks $TASKS --methods psf_fixed psf psf_cl --seeds $SEEDS --decisions 40000 --workers 4 --out "$out")
  (cd "$SNAP" && "$PY" -m scripts.sg_calibration --tasks SafetyPointGoal1-v0 SafetyCarGoal1-v0 --seeds $SEEDS --n-train 8000 --n-test 3000 --workers 4 --source "$out" --out "$ROOT/results/${TAG}_e1_sg")
  (cd "$SNAP" && "$PY" -m scripts.calibration_stats --input "$ROOT/results/${TAG}_e1_sg/gaps_per_seed.csv" --out "$ROOT/results/${TAG}_e1_sg" --prefix e1_sg --group task bound shield)
  (cd "$SNAP" && "$PY" -m scripts.e7b_analyze --dir "$out")
}

run_baselines() {
  require_new "$ROOT/results/${TAG}_omnisafe"
  (cd "$SNAP" && "$PY" -m scripts.record_experiment_metadata --manifest "$SNAP/../MANIFEST.json" --out "$ROOT/results/${TAG}_omnisafe/metadata.json")
  (cd "$SNAP" && "$PY" -m scripts.omnisafe_runs --algorithms SACLag PPOLag CPO --safety-envs $TASKS --seeds $SEEDS --workers 3 --out "$ROOT/results/${TAG}_omnisafe")
  (cd "$SNAP" && "$PY" -m scripts.omnisafe_analyze --dir "$ROOT/results/${TAG}_omnisafe")
}

case "$STAGE" in
  e1) run_e1 ;;
  safetygym) run_safetygym ;;
  baselines) run_baselines ;;
  all) run_e1; run_safetygym; run_baselines ;;
  *) echo "stage must be e1, safetygym, baselines, or all" >&2; exit 2 ;;
esac
