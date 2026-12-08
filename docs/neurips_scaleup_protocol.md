# Frozen NeurIPS scale-up protocol

This protocol addresses the three weaknesses identified in the pre-scale-up audit: E1 was not tied to a release manifest, the external Safety-Gymnasium experiment had three seeds, and the external comparison lacked a conventional safe-RL reference.

Create the immutable input tree first:

```bash
python -m scripts.freeze_release --tag neurips_20261024_protocol
bash scripts/neurips_scaleup.sh all runs/neurips_20261024_protocol/code_snapshot
```

`MANIFEST.json` records SHA-256 digests of all released source files and versions of Python packages. Store console logs, the manifest, raw `.npz` data, checkpoints, and CSV summaries together; do not modify the snapshot after this command begins. For every support-aware conformal analysis, executed episodes are split into disjoint predictor-fit, support-parameter-tuning, and final-quantile-calibration roles; only the final role is used to compute the reported conformal quantile.

## Pre-specified cells

| Study | Cells | Replicates | Primary outcomes |
| --- | --- | ---: | --- |
| E1 point robot | nominal, field, and gain dynamics; unfiltered and four shield strengths | 10 | executed/rejected empirical coverage, intervention rate, support distance, estimated action-shift slope |
| Safety-Gymnasium | PointGoal1, PointGoal2, CarGoal1 × SAC, fixed-margin filter, adaptive filter, closed-loop filter | 10 | episodic cost, return, intervention fraction, uncertified fraction |
| Safety-Gymnasium calibration | PointGoal1, CarGoal1 × three shield strengths × four residual bounds | 10 | executed/rejected coverage gap and interval width |
| Conventional CMDP baselines | the same three Safety-Gymnasium tasks × SACLag, PPOLag, CPO | 10 | official environment cost, return, environment steps, wall-clock time |

All paired comparisons use matched task, seed, and seed-independent evaluation episodes. Report all seeds, the mean with a 95% bootstrap confidence interval, paired effect sizes, and a Holm correction within each declared outcome family. Do not pool tasks as independent replicates. SACLag gets 200k external environment steps; PPOLag and CPO get 500k; this reflects their usual off-policy/on-policy budgets and must be reported as a compute-budget difference, not called matched samples. The predictive-filter methods each receive 40k agent decisions (five simulator steps per decision).

## Required ablations and reporting

The frozen runner executes all of the following after raw data collection:

* E1 action-independent nominal-noise control versus action-dependent field and gain variants;
* intervention-magnitude bins, the action-shift decomposition, and its empirical bound check;
* constant/no-residual, MLP/global, MLP/support, local kNN conformal, covariate-shift weighted conformal, KMM-based weighted conformal, and conformalised-ensemble residual bounds;
* a calibration-size × target-miscoverage sensitivity grid; and
* a matched-label-budget oracle ablation, replacing half of executed training labels with clone-labelled rejected actions to test whether action support rather than model capacity repairs rejected coverage; and
* a counterfactual-blind negative control: executed coverage is reported beside the actual rejected-action coverage, demonstrating that rejected coverage is unidentifiable without the simulator clone.

The local method uses a fixed pre-specified neighbourhood and is an empirical comparator, not a conditional-coverage guarantee. The fitted-ratio weighted method estimates an executed-to-rejected covariate ratio using only fit-split covariates. The KMM comparator instead solves the bounded kernel-mean-matching quadratic program on covariates and extends its source weights by a Gaussian-kernel smoother. Both retain the weighted-conformal infinity mass and must report its infinite-width rate. Both are interpretable only under overlap; neither supplies a rejected-action coverage guarantee.

## Post-run audit

Before writing claims, run the read-only audit from the project root:

```bash
python -m scripts.omnisafe_analyze --dir results/neurips_20261025_corrected_omnisafe
python -m scripts.validate_frozen_runs --tag neurips_20261025_corrected
```

The audit verifies manifests, recorded hardware/package metadata, ten distinct seeds per analysis cell, declared step budgets, and long-horizon checkpoints.  Adding KMM changes analysis code, so any result claiming a KMM comparison must be generated under a new frozen snapshot rather than appended to the existing manifest.

The 300k-step persistence study reports per-seed final return, return AUC, steps to threshold, training cost, collision episodes, final collision rate, intervention rate, and solver failures. Its `*_safety_return_frontier.csv` reports bootstrap intervals for return and each safety axis. Shared seeds are compared with paired effects, paired tests, and Holm correction; final return alone is not a headline outcome.

`calibration_stats.py`, `e7b_analyze.py`, and `omnisafe_analyze.py` emit per-seed CSVs, paired bootstrap intervals, and Holm-adjusted tests. Safety results must present final cost, return, intervention fraction, and uncertified fraction in the same table. The runner writes package/hardware metadata and each predictive-filter run's simulator-step and wall-clock records alongside the data.

The paper must continue to describe the point robot as the controlled mechanism study. The external suite is confirmatory only after this protocol completes; until then, its existing three-seed results remain pilot evidence.
