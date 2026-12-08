# Closed-loop calibration frontier

`scripts/sg_closed_loop_frontier.py` is the remaining confirmatory experiment.
It is a **fixed-policy** study: the frozen unfiltered SAC policy, calibration
trajectories, evaluation seeds, and task are identical across every method.
It therefore estimates the effect of a calibration rule on the safety filter,
not a retraining or sample-efficiency effect.

The relevant metrics are return, environment cost, cost-episode rate,
intervention rate, uncertified rate, rejected-action coverage, rejected-action
collision rate, interval width, simulator steps, and wall-clock time.  MRR and
nDCG are not used: they are ranking metrics and have no scientific meaning for
continuous-control trajectories.

## Required CarGoal1 run

Freeze the code after the frontier scripts have been added, then run the exact
command below from the repository root.  The calibration data are immutable
executed-only trajectories from the frozen external calibration study.  The
MuJoCo clone is used only for evaluation of rejected actions.

```bash
conda activate safenav
cd "/home/vm-user/Desktop/reinforecement "

ROOT="$(pwd -P)"
TAG="neurips_20261112_closed_loop_frontier"
OUT="$ROOT/results/${TAG}_cargoal1"

python -m scripts.freeze_release --tag "$TAG"
SNAP="$ROOT/runs/$TAG/code_snapshot"

(
  cd "$SNAP" || exit
  python -m scripts.record_experiment_metadata \
    --manifest "$ROOT/runs/$TAG/MANIFEST.json" \
    --out "$OUT/metadata.json"

  python -m scripts.sg_closed_loop_frontier \
    --task SafetyCarGoal1-v0 \
    --source "$ROOT/results/neurips_20261025_corrected_safetygym" \
    --calibration-source "$ROOT/results/neurips_20261025_corrected_e1_sg" \
    --out "$OUT" \
    --methods constant_no_residual global_mlp local_knn weighted_shift \
              kmm_cp ensemble sift_nosupport sift \
    --alphas 0.20 0.15 0.10 0.05 \
    --seeds 0 1 2 3 4 5 6 7 8 9 \
    --episodes 50 --workers 4

  python -m scripts.analyze_sg_closed_loop_frontier \
    --dir "$OUT" --reference global_mlp
)
```

This produces 320 reported method--coverage--seed rows.  `sift_nosupport` is
retained as an explicit ablation label, but it is implementation-equivalent to
`global_mlp`; the runner reuses its paired result rather than wasting compute
on a duplicate rollout, and excludes it from Holm-corrected comparisons.

Run a one-seed smoke test before the full batch:

```bash
python -m scripts.sg_closed_loop_frontier \
  --task SafetyCarGoal1-v0 \
  --source results/neurips_20261025_corrected_safetygym \
  --calibration-source results/neurips_20261025_corrected_e1_sg \
  --out /tmp/cargoal1_frontier_smoke \
  --methods global_mlp sift --alphas 0.10 --seeds 0 --episodes 2 --workers 1
```

## Optional pre-specified second external task

Only run this if the task is selected *before* inspecting its calibration
result.  Do not rerun PointGoal1 or PointGoal2: they are completed negative
cases.  Replace `SafetyPRE_SPECIFIED-v0` with the recorded task identifier and
use a fresh tag.  First create its SAC/model/calibration source, then run the
same frontier command with those two new output directories.

```bash
TASK="SafetyPRE_SPECIFIED-v0"
ROOT="$(pwd -P)"
TAG="neurips_20261112_second_external_task"
SNAP="$ROOT/runs/neurips_20261112_closed_loop_frontier/code_snapshot"
SRC="$ROOT/results/${TAG}_predictive"
CAL="$ROOT/results/${TAG}_calibration"
OUT="$ROOT/results/${TAG}_frontier"

(
  cd "$SNAP" || exit
  python -m scripts.record_experiment_metadata \
    --manifest "$ROOT/runs/neurips_20261112_closed_loop_frontier/MANIFEST.json" \
    --out "$SRC/metadata.json"
  python -m scripts.sg_predictive --tasks "$TASK" --methods sac \
    --seeds 0 1 2 3 4 5 6 7 8 9 --decisions 40000 --workers 4 --out "$SRC"
  python -m scripts.psf_closed_loop_errors --task "$TASK" --backup brake --samples 600 --out "$SRC"
  python -m scripts.psf_closed_loop_errors --task "$TASK" --backup coast --samples 600 --out "$SRC"
  python -m scripts.sg_calibration --tasks "$TASK" \
    --seeds 0 1 2 3 4 5 6 7 8 9 --n-train 8000 --n-test 3000 --workers 4 \
    --source "$SRC" --out "$CAL"
  python -m scripts.calibration_stats --input "$CAL/gaps_per_seed.csv" \
    --out "$CAL" --prefix second_task --group task bound shield
  python -m scripts.sg_closed_loop_frontier --task "$TASK" --source "$SRC" \
    --calibration-source "$CAL" --out "$OUT" \
    --alphas 0.20 0.15 0.10 0.05 --seeds 0 1 2 3 4 5 6 7 8 9 \
    --episodes 50 --workers 4
  python -m scripts.analyze_sg_closed_loop_frontier --dir "$OUT" --reference global_mlp
)
```

The optional task protocol creates new raw data and must not be described as a
replication unless the task choice and its action-dependent-misfit rationale
are documented before execution.
