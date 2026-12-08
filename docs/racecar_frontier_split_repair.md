# Racecar closed-loop frontier: split-support repair

## What failed

The first frozen Racecar frontier release (`neurips_20261207_racecar_frontier_checkpoint`)
stopped before producing final results.  Its durable checkpoint contained 138 of 280 independent
cells.  No partial cell is used for analysis or reporting.

The failure occurred for calibration seed 4.  The raw trajectory contains 105 proposed actions
at shield interventions, but the original random **episode** split assigned every intervention
episode to the tuning or final-calibration subset.  The fitting subset therefore had zero rejected
action covariates, which makes the density-ratio and KMM comparators undefined.

## Repair

The replacement release uses the same raw trajectories, fixed SAC policy, 10 seeds, methods,
coverage levels, evaluation episodes, simulator-step budget, and statistical analysis.  It changes
only split construction:

1. Form the original disjoint random episode split.
2. If its fitting subset has no intervention, swap one complete intervention-containing episode
   into the fitting subset and swap one complete fitting episode into that intervention episode's
   prior role.
3. Select the swapped episode using the seeded random generator and intervention indicators only.
   Do not inspect counterfactual error, coverage, return, cost, or any method outcome.

This preserves split sizes and episode-level separation.  It guarantees the covariate-only target
sample required by the pre-specified density-ratio and KMM comparators.  Validation on all ten
lambda-1 raw files yields fitting-split rejected-action counts of 492, 374, 469, 202, 49, 94, 446,
352, 435, and 373 for seeds 0--9, respectively.

## Reporting rule

Report only the replacement frozen release and identify this split-support repair in the protocol
and reproducibility materials.  Do not merge or cherry-pick any partial cells from the failed
release.
