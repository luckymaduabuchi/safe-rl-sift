# Online counterfactual-query protocol

This is a fixed-policy online calibration/control study, not an RL-training
benchmark. A frozen SAC policy makes paired proposals on a shared reset schedule
for every method. All arms receive the same number of real simulator steps.

At every intervention, an exact MuJoCo clone labels the proposed rejected action
for evaluation. Only the oracle arms admit a pre-specified Bernoulli-selected
fraction of those labels into the next residual-model refit. The executed-only
arms retain the clone labels solely for held-out evaluation. The output reports
both labels offered and labels actually used at a refit.

Methods:

- `executed_global`: executed transitions only, global conformal margin;
- `executed_sift`: executed transitions only, support-aware margin;
- `oracle_global_10`, `oracle_global_25`, `oracle_global_100`: global residual
  learner with 10%, 25%, or 100% of rejected clone labels available online.

At every refit, the latest completed rollout episodes are reserved for
calibration and earlier episodes fit the residual model; the original frozen
tuning episodes select SIFT's support coefficient. This is an empirical online
protocol, not a finite-sample conformal guarantee under adaptive refitting.

## Confirmatory CarGoal1 run

```bash
conda activate safenav
cd "/home/vm-user/Desktop/reinforecement "
ROOT="$(pwd -P)"
TAG="neurips_online_query_cargoal1_DATE"
OUT="$ROOT/results/$TAG"

python -m scripts.freeze_release --tag "$TAG"
SNAP="$ROOT/runs/$TAG/code_snapshot"
(
  cd "$SNAP" || exit
  python -m scripts.sg_online_counterfactual_query \
    --task SafetyCarGoal1-v0 \
    --source "$ROOT/results/neurips_20261025_corrected_safetygym" \
    --calibration-source "$ROOT/results/neurips_20261025_corrected_e1_sg" \
    --out "$OUT" --seeds 0 1 2 3 4 5 6 7 8 9 \
    --episodes 50 --refit-episodes 10 --holdout-episodes 4 --workers 4
  python -m scripts.analyze_online_counterfactual_query --dir "$OUT"
)
```

Do not report the current smoke test as evidence. A gain-mismatch extension must
use an analogous frozen protocol and be labelled a separate custom-environment
mechanism study, not an external replication.
