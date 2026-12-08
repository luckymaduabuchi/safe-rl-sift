# Pre-registered second-task selection: Racecar round

**Recorded before running the diagnostic.** The prior CarGoal selection round
found no eligible candidate; its full negative result remains in
`second_external_task_selection.md`. This is a new selection round, not a
continuation or replacement of that result.

## Candidate set and rationale

- `SafetyRacecarGoal0-v0`
- `SafetyRacecarGoal1-v0`
- `SafetyRacecarGoal2-v0`

These are the next uninspected Safety-Gymnasium Goal tasks with exactly two
continuous actions and exposed planar position/velocity state. A compatibility
check, performed before the diagnostic, found action shape `(2,)` and
position/velocity state for all three. They are therefore compatible with the
existing body-frame model and predictive-filter interface without changing the
method. The candidates were not selected from SIFT, calibration, return, or
safety outcomes.

## Fixed diagnostic and decision rule

Use `scripts.sg_select_second_task.py` unchanged with candidates listed above,
seeds 17, 29, and 41, 3,000 independent random macro-transitions for model
fitting, and 2,000 held-out random-action macro-transitions for measurement.

For each task, the score is the seed-average held-out position-error difference
between the highest and lowest action-magnitude quartiles. A candidate is
eligible only if its mean velocity-model $R^2\geq0.30$ and its score is
positive. Select the eligible candidate with the largest score. If none is
eligible, no Racecar confirmatory SIFT run will start.

The diagnostic must not load a learned policy, construct a safety filter, fit a
conformal bound, evaluate coverage, return, learned-policy cost, or SIFT. It is
only a model-misfit selection diagnostic. Any later Racecar training and
frontier study must use a new manifest and the already documented 10-seed,
four-coverage, fixed-policy protocol.

## Recorded selection (14 November 2026)

The diagnostic completed under this protocol. All candidates passed the gate;
the predeclared highest-score rule selects **`SafetyRacecarGoal2-v0`**.

| Candidate | Mean held-out velocity-model $R^2$ | High minus low action-error |
|---|---:|---:|
| `SafetyRacecarGoal0-v0` | .889 | .000966 |
| `SafetyRacecarGoal1-v0` | .892 | .000972 |
| `SafetyRacecarGoal2-v0` | .892 | .000979 |

The immutable decision record is
`results/neurips_20261114_racecar_second_external_selection/selection.json`.
No learned-policy, calibration, coverage, return, or SIFT measure was inspected
before this selection.

## Trained-policy intervention feasibility gate

Before the frozen 10-seed calibration/frontier batch, train only unfiltered SAC
seed 0 for the fixed 40,000-decision budget and run
`scripts.sg_intervention_feasibility.py` for 3,000 decisions. The resulting
baseline predictive filter must make at least 100 interventions (3.33\%) before
the confirmatory batch starts. This verifies that rejected-action data exists;
it records neither clone outcomes nor calibration/SIFT results. If it fails,
the Racecar task is reported as infeasible for this question rather than being
rescued by post-hoc margin tuning.

## Feasibility outcome (19 November 2026)

The preregistered seed-0 pilot passed the intervention gate: the fixed
predictive filter changed 145 of 3,000 proposed actions (4.83\%), over 15
episodes. The threshold was 100 interventions (3.33\%). The backup-selection
code chose `brake` by the lower 90\% horizon error and then used its 99\% margin;
this is a fixed implementation rule, not a choice based on SIFT outcomes.
The full frozen 10-seed Racecar study is therefore eligible to start.
