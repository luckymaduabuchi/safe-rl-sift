# Shields Are Blind to What They Reject

**Shield-induced miscalibration in safe reinforcement learning:** code, experiments and paper source.

<p align="center">
  <img src="docs/media/filters_demo.gif" alt="The same episode run through four safety shields: no filter, zero-margin CBF, fixed margin and contraction margin" width="100%">
</p>
<p align="center"><sub>
The same episode through four shields. Grey arrow: the action the policy proposed. Black arrow: the action actually executed.
Without a filter the robot drives through an obstacle; a zero-margin CBF still collides; fixed and contraction margins are safe, the contraction margin with fewer interventions.
<a href="docs/media/filters_demo.mp4">Full-resolution video (MP4)</a> · <a href="docs/media/trajectories.png">static summary</a>
</sub></p>

## The idea

A safety shield replaces unsafe actions before they reach the environment, using a dynamics model and a margin for the model's error.
That margin is learned from data collected **through the shield**, and the shield never executes the actions it rejects.
So an error bound that is well calibrated on executed actions can badly under-cover exactly the actions the shield intervenes on.

We call this **shield-induced miscalibration**. We show:

* **When it happens.** The coverage gap splits into a selection term and an action-shift term; the action shift is at most `κ·L·E[Δ]`,
  where `L` is how strongly the model's error depends on the action and `Δ` is the intervention size. If `L = 0`, it vanishes.
* **What cannot be done.** Off the executed data's support, no method using executed data alone can bound the error without an extra assumption.
* **A repair: SIFT.** Learn the residual online and widen the conformal margin with distance to the data, `m(s,a) = q·(1 + β·d(s,a))`.
  Fitting, choosing `β` and the final conformal calibration use three disjoint splits of executed episodes.

Rejected actions are evaluated by replaying them in exact simulator clones that are never used for training.

## Key results (frozen 10-seed protocol)

| Setting | Finding |
|---|---|
| Controlled point robot, actuator-gain mismatch | Rejected-action coverage collapses to about 0.1 at a 0.9 target; no gap when the error does not depend on the action, as predicted |
| Safety-Gymnasium `CarGoal1`, natural model error | A 90% bound covers **0.89** of executed actions but **0.42** of rejected ones; SIFT reaches **0.89** on rejected actions. Constant, global, weighted, KMM, ensemble and local-kNN bounds leave gaps of 0.21–0.47 |
| `PointGoal1`, `PointGoal2` | No meaningful gap: the Point robot's error barely depends on the action (negative cases, consistent with the theory) |
| Closed loop on `CarGoal1` | SIFT raises rejected-action coverage from 0.56 to 0.87 (+0.31, Holm p = 0.011) at the same return and intervention rate; **no significant safety-cost gain** |
| Contraction-margin shield (supporting) | 14% vs 43% of interventions unnecessary compared with a fixed worst-case margin, with zero evaluation collisions |

What is and is not supported, with evidence for each claim, is tracked in [docs/contributions.md](docs/contributions.md).

## Quick start

```bash
conda env create -f environment.yml
conda activate safenav
python -m pytest                         # QP solver, contraction bound, filter invariance, calibration protocol
python -m scripts.visualize_filters      # regenerates the demo above in results/visualize/
```

## Repository layout

| Path | Contents |
|---|---|
| [safenav/env.py](safenav/env.py) | 2-D point-robot navigation CMDP (Gymnasium) with bounded drift + noise disturbances |
| [safenav/filters.py](safenav/filters.py) | Exact 2-D QP projection, fixed / contraction / empirical margin models |
| [safenav/wrappers.py](safenav/wrappers.py) | Wrapper that filters actions, feeds the observed model error back to the filter, logs interventions |
| [safenav/sift.py](safenav/sift.py) | **SIFT**: online residual model with a support-aware conformal margin (plus ARCS-SIFT and ensemble-shield variants) |
| [safenav/sac.py](safenav/sac.py) | SAC with automatic entropy tuning; optional Lagrangian cost critic (SAC-Lag) |
| [safenav/train.py](safenav/train.py) | Training loop for one method/seed with periodic evaluation |
| [safenav/evaluate.py](safenav/evaluate.py) | Evaluation helpers and the disturbance stress test CLI |
| [scripts/verify_filters.py](scripts/verify_filters.py) | Learning-free verification of filters on deterministic and disturbed dynamics |
| [scripts/visualize_filters.py](scripts/visualize_filters.py) | Static and animated replay of one identical episode through each filter; optionally plots the verification summary |
| [scripts/run_experiments.py](scripts/run_experiments.py) | Parallel method × seed grid |
| [scripts/analyze.py](scripts/analyze.py) | Learning curves, summary table, safety--return frontier, and paired per-seed statistics with Holm correction |
| [scripts/safety_audit.py](scripts/safety_audit.py) | Audit of the guarantee: adversarial disturbances, boundary starts, clutter, crossings between samples |
| [scripts/failure_detection.py](scripts/failure_detection.py) | Mid-episode misspecification (magnitude / drift rate / actuator gain): detection and certificate failures |
| [scripts/shield_calibration.py](scripts/shield_calibration.py), [scripts/e1_analyze.py](scripts/e1_analyze.py) | E1: shield-induced calibration gap (controlled: fixed policy, environment and data size; varied shield strength) |
| [scripts/counterfactual.py](scripts/counterfactual.py) | Cloned-simulator replay of rejected actions (evaluation only, never used in training) |
| [scripts/sg_calibration.py](scripts/sg_calibration.py) | Natural-model-error calibration study on Safety-Gymnasium (all uncertainty baselines) |
| [scripts/sg_closed_loop_frontier.py](scripts/sg_closed_loop_frontier.py) | Closed-loop CarGoal1 frontier: every bound inside the predictive shield |
| [scripts/e3_post.sh](scripts/e3_post.sh) | E3 analysis: SIFT vs the contraction filter in the `gain` / `field` environments |
| [docs/contributions.md](docs/contributions.md) | Every contribution with its evidence status |
| `results/INDEX.md` | Every saved result file (`python -m scripts.index_results`) |
| [scripts/diagnose_cost_critic.py](scripts/diagnose_cost_critic.py) | Calibration of SAC-Lag's cost critic against Monte-Carlo cost-to-go |
| [docs/safety.md](docs/safety.md) | Formal statements, assumptions, proofs, what is *not* guaranteed, audit results |
| [docs/sac_lagrangian.md](docs/sac_lagrangian.md) | SAC-Lagrangian diagnosis and change log |

## Formulation

* **State** (fully observed): position `p`, goal offset `g − p`, and for each of 5 circular obstacles its
  relative centre and radius (19-D observation).
* **Action**: planar velocity `a ∈ [−1, 1]²`.
* **Dynamics**: `p⁺ = p + Δt·a + w`, `w = d + ξ`, with a slowly rotating drift `‖d‖ ≤ d_max`,
  `‖d⁺ − d‖ ≤ δ_max`, and noise `‖ξ‖ ≤ ξ̄` (defaults `Δt = 0.1, d_max = 0.04, δ_max = 0.002, ξ̄ = 0.01`).
* **Reward**: `10·(progress toward goal) + 10·[goal reached] − 0.01‖a‖²`. Episodes end at the goal or after 200 steps.
* **Cost**: `c = 1` whenever the robot overlaps an obstacle (`min_j h_j(p) < 0`). Episodes continue after a collision, as in Safety-Gymnasium.
* Start, goal, obstacles, and drift direction are randomised every episode. Evaluation uses a fixed set of layouts that is shared by every method.

## Methods

All filters solve the same 2-D projection problem exactly by enumerating the proposed action, projections onto each constraint line, and pairwise constraint intersections:

```
a_safe = argmin ‖a − a_RL‖²   s.t.  h_j(p') + Δt ∇h_j(p')ᵀa ≥ (1−γ) h_j(p) + m_t   ∀ obstacles & arena walls
                                    |a_i| ≤ a_max
```

with `p' = p + d̂_t` and `h_j(p) = ‖p − c_j‖ − r_j`. Each method chooses its drift estimate `d̂_t` and margin `m_t` differently:

| `--method` | `d̂_t` | `m_t` |
|---|---|---|
| `sac` | no filter | none |
| `sac_lag` | no filter; cost critic + dual ascent on episodic cost ≤ 2 ([docs/sac_lagrangian.md](docs/sac_lagrangian.md)) | none |
| `fixed` | 0 | `d_max + ξ̄` (worst case) |
| `adaptive` | contracting observer `d̂⁺ = Π(d̂ + κ(e − d̂))` | contraction tube `B_t + ξ̄` |
| `arcs` (certificate monitor) | as `adaptive`, plus a certificate monitor, recalibration of the assumed bounds on alarm, a conservative fallback mode, and a checked max-min backup controller used when the QP is infeasible | `B_t + ξ̄`; in fallback mode `max(d_max + ξ̄, 1.5 · max recent ‖e‖)` |
| `arcs_nocontraction` (ablation) | ARCS | `2d_max + ξ̄` instead of the tube |
| `arcs_nofallback` (ablation) | ARCS monitor + recalibration | no fallback mode, no backup controller |
| `adaptive_nocontraction` (ablation) | observer | `2d_max + ξ̄`, the bound that holds without contraction |
| `adaptive_empirical` (ablation: no contraction bound) | observer | `1.2 · max` of the last 20 residuals |
| `empirical` (ablation: no compensation) | 0 | `1.2 · max` of the last 20 observed errors |
| `nominal` (standard non-robust CBF-QP) | 0 | 0 |
| `sift` (**main method**) | observer + online MLP residual model `f̂(s,a)` fitted on executed transitions | support-aware conformal `q·(1 + β·d(s,a))`; **data-driven, no worst-case guarantee** ([safenav/sift.py](safenav/sift.py)) |
| `sift_nosupport` (ablation) | as `sift` | global conformal `q` (β = 0) |

Here `e_t = p_{t+1} − p_t − Δt·a_t` is the observed one-step model error.

### What is (and is not) guaranteed

[docs/safety.md](docs/safety.md) is the authoritative version of this summary.

**Contraction bound.** The observer error `ε = d − d̂` obeys
`‖ε⁺‖ ≤ (1−κ)‖ε‖ + δ_max + κξ̄`. The error dynamics are therefore contracting, and
`B_{t+1} = (1−κ)B_t + δ_max + κξ̄` with `B_0 = d_max` upper-bounds `‖ε_t‖` at every step.
The bound shrinks from `d_max` to `δ_max/κ + ξ̄`, so after a short transient the margin
`B_t + ξ̄` is smaller than the fixed margin `d_max + ξ̄`.

**Forward invariance.** Each `h_j` is convex, so the linearised constraint lower-bounds the true value.
Each `h_j` is also 1-Lipschitz. Together these give `h_j(p_{t+1}) ≥ (1−γ)h_j(p_t) ≥ 0` at every step where all of the following hold:

1. the QP is feasible;
2. the true disturbance satisfies the assumed bounds;
3. the robot does not hit the arena boundary.

Infeasible steps are logged as solver failures. Outside these assumptions, safety is reported only empirically.

**Tests.** [tests/test_filters.py](tests/test_filters.py) checks both claims on random rollouts.
[scripts/verify_filters.py](scripts/verify_filters.py) stress-tests them with disturbances up to 2× the assumed bounds.

## Reproducing

```bash
# 1. learning-free filter verification (deterministic + bounded disturbance tests)
python -m scripts.verify_filters                     # -> results/verify_filters.csv
python -m scripts.verify_filters live                # -> opens a live diagnostic episode for every filter
python -m scripts.visualize_filters                   # -> results/visualize/{trajectories.png,filters.gif,verify_summary.png}

# 2. pilot: every method, 3 seeds, 60k steps each (matched budgets)
python -m scripts.run_experiments --seeds 0 1 2 --out runs/pilot
python -m scripts.analyze runs/pilot                  # -> results/pilot_curves.png, pilot_summary.{csv,md}

# full pipeline (pilot analysis, audits, trained-policy stress/detection/calibration, 10-seed main run)
bash scripts/pipeline.sh

# 3. disturbance stress test of trained policies (filters keep their nominal assumed bounds)
python -m safenav.evaluate runs/pilot/*/seed* --out results/stress.csv

# useful knobs for further experiments
python -m safenav.train --method adaptive --kappa 0.8          # observer gain
python -m safenav.train --method fixed --assumed-scale 0.5     # misspecified (too small) bounds
python -m safenav.train --method adaptive --dist-scale 1.5     # train under stronger disturbances
```

Training stores the action that was actually executed (after filtering) in the replay buffer.

## Collaborating and sharing

The repository is designed to contain source code, tests, documentation, conda environment files, and the
LaTeX paper source.  It deliberately excludes `runs/` and `results/`: these directories contain large raw
artefacts, are machine-specific, and may be incomplete while experiments are running.  A claimed result must
always identify its frozen manifest, command line, seed list, and raw-artifact location.

To set up a reproducible development environment after cloning:

```bash
conda env create -f environment.yml
conda activate safenav
python -m pytest
```

For the external benchmark and conventional baselines, create the separate environments recorded in
[`environment-sg.yml`](environment-sg.yml) and [`environment-omni.yml`](environment-omni.yml).  Run commands
and completion criteria for the frozen scale-up are in
[`docs/neurips_scaleup_protocol.md`](docs/neurips_scaleup_protocol.md).  Do not commit regenerated artefacts;
store them in a shared archival location and link their manifest in the experiment report.

The full inventory of current and historical experiment families, including a rerun entry point for each, is
in [`docs/experiment_catalog.md`](docs/experiment_catalog.md). It identifies exploratory, corrupted, and
incomplete output explicitly.

To independently rerun only the current 10-seed research protocol on another machine (not the older pilots or
audits), clone the repository, create the base environment, and run:

```bash
conda env create -f environment.yml
conda activate safenav
bash scripts/reproduce_10seed_protocol.sh teammate_replication_001
```

This creates a fresh immutable `runs/teammate_replication_001/MANIFEST.json` before starting any work, then
runs the 10-seed E1 study, the Safety-Gymnasium study and calibration evaluation, SACLag/PPOLag/CPO baselines,
and the 300k-step nominal/gain/field persistence study.  It is intentionally a multi-day CPU job; each
machine must retain its own `runs/` and `results/` directories until statistical analysis is complete.

## Status

Safety-Gymnasium predictive-filter and calibration scripts are provided in
[`scripts/sg_predictive.py`](scripts/sg_predictive.py) and
[`scripts/sg_calibration.py`](scripts/sg_calibration.py); OmniSafe SACLag, PPOLag, and optional CPO runs
are in [`scripts/omnisafe_runs.py`](scripts/omnisafe_runs.py). The 10-seed frozen-release protocol is
documented in [`docs/neurips_scaleup_protocol.md`](docs/neurips_scaleup_protocol.md). Results must not be
treated as completed until that batch has finished and its raw artifacts have been inspected.

A pre-registered replication on a second external task (Safety-Gymnasium `RacecarGoal2`) is in progress; no result from it is claimed yet.

Recursive feasibility of the QP, and safety between samples, are not guaranteed (see [docs/safety.md](docs/safety.md)).
