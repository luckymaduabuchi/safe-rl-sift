# Pre-registered selection of a second external task

**Recorded before task-specific SAC training, calibration, or any SIFT outcome
is inspected.**  The already completed `SafetyPointGoal1-v0` and
`SafetyPointGoal2-v0` studies remain negative-transfer cases and will not be
rerun as candidates. `SafetyCarGoal1-v0` is the completed positive external
case and will not be reused as a replication candidate.

## Candidate set

- `SafetyCarGoal0-v0`
- `SafetyCarGoal2-v0`

Both candidates use the same two-action car morphology and MuJoCo interface as
the completed CarGoal1 study, so the identified body-frame model and predictive
filter are applicable without changing the method. They differ only in benchmark
difficulty/configuration. This selection is based on simulator compatibility,
not on an observed SIFT result.

## Selection diagnostic and decision rule

Run `python -m scripts.sg_select_second_task` with seeds 17, 29, and 41.  For
each task/seed, it fits the existing linear model to 3,000 independent random
macro-transitions and measures 2,000 held-out random-action transitions. It
then computes the mean position-error difference between the highest and lowest
quartiles of action magnitude.

Eligible candidates must have mean held-out velocity-model $R^2\geq0.30$ and a
positive mean high-minus-low action-error difference. Select the eligible task
with the largest difference. If no candidate is eligible, no second external
replication will be claimed and a new candidate set must be preregistered.

The diagnostic may not load a trained policy, construct a safety filter, fit a
conformal bound, measure coverage, evaluate return/cost under a learned policy,
or inspect SIFT. Its only role is to select a task where the project model has
measurable action-dependent held-out error.

## Confirmatory study after selection

After the script records its selection, freeze a new manifest and use the
selected task for: unfiltered SAC training, model/backup identification,
executed-only three-way calibration, and the same 10-seed four-coverage
closed-loop frontier used for CarGoal1. The methods, seed count, metrics,
statistics, and exclusions are those in `closed_loop_frontier_protocol.md`.

## Recorded outcome (14 November 2026)

The preregistered diagnostic completed with the exact protocol above. Neither
candidate passed the positive action-dependence gate, so **no second task was
selected and no task-specific policy training, calibration, or frontier run was
started**.

| Candidate | Mean held-out velocity-model $R^2$ | High minus low action-error | Eligible |
|---|---:|---:|---|
| `SafetyCarGoal0-v0` | .680 | -.00569 | No |
| `SafetyCarGoal2-v0` | .680 | -.00541 | No |

The immutable diagnostic output is
`results/neurips_20261114_second_external_selection_v3/`. A further candidate
set would need a new, dated preregistration and a rationale independent of
SIFT outcomes before any additional selection diagnostics run.
