# Counterfactual simulator-query ablation

This protocol answers a deliberately limited question: if an exact simulator
can reveal some rejected-action transitions during data collection, does direct
residual supervision reduce the rejected-action coverage failure more than an
executed-data-only support correction?

It is an **oracle ablation**, not a practical robotics baseline. A real deployed
shield normally cannot execute the rejected action, and therefore cannot obtain
its outcome. The reported number of counterfactual queries is part of the
method's input budget and must appear with every result. Do not call this a
matched real-environment interaction comparison or claim that it is deployable.

## Design

- Use immutable `raw/*.npz` trajectories from the frozen E1-SG protocol.
- Split episodes into predictor-fit, support-tuning, and final-calibration roles.
- Train a residual on all **executed** fitting transitions plus a pre-specified
  fraction of fitting-split rejected clone labels.
- Select SIFT's support parameter and calibrate the conformal radius with
  executed transitions only. Neither operation sees a test clone label.
- Evaluate on fresh rejected clone labels and fresh executed transitions.
- Sweep query fractions `0, .10, .25, 1.0`, with `0` reproducing the
  executed-data-only learner under the same implementation.

The query selection is by complete fitting episodes, random from the seed-derived
RNG and independent of residual errors, coverage, return, cost, and test data.
The independent inferential unit remains the seed, not an individual transition.

## Run

First run a smoke test:

```bash
conda activate safenav
cd "/home/vm-user/Desktop/reinforecement "

python -m scripts.sg_counterfactual_query_ablation \
  --source results/neurips_20261025_corrected_e1_sg \
  --out /tmp/oracle_query_smoke \
  --task SafetyCarGoal1-v0 --shield 1.0 --seeds 0 \
  --query-fractions 0 1 --workers 1
```

For a confirmatory follow-up, freeze the implementation and use the full 10-seed run:

```bash
ROOT="$(pwd -P)"
TAG="neurips_COUNTERFACTUAL_QUERY_DATE"
python -m scripts.freeze_release --tag "$TAG"
SNAP="$ROOT/runs/$TAG/code_snapshot"
OUT="$ROOT/results/${TAG}_cargoal1"

(
  cd "$SNAP" || exit
  python -m scripts.sg_counterfactual_query_ablation \
    --source "$ROOT/results/neurips_20261025_corrected_e1_sg" \
    --out "$OUT" --task SafetyCarGoal1-v0 --shield 1.0 \
    --seeds 0 1 2 3 4 5 6 7 8 9 \
    --query-fractions 0 .10 .25 1 --workers 4
)
```

`per_seed.csv` includes coverage, width, error, and actual oracle-query counts;
`summary.csv` is descriptive only. Before drawing inferential conclusions, add
pre-specified seed-paired contrasts and Holm correction to the frozen analysis.
The completed `neurips_20261210_counterfactual_query_cargoal1` run is an
exploratory immutable-data follow-up; it was not part of the original frozen
claim family. This offline ablation does **not** establish online policy-learning value. A
separate online experiment would need to inject the query immediately after an
intervention, refit by a frozen schedule, and evaluate a fresh policy rollout
under equal real simulator steps and separately disclosed clone-query budgets.
