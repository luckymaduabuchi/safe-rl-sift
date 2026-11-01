# SAC-Lagrangian baseline: diagnosis and change log

SAC-Lagrangian is the constrained-RL baseline. Every change to it is listed here, together with
the evidence that motivated it. Runs from earlier versions are kept on disk for comparison.

## Formulation (unchanged throughout)

The constraint is on the expected episodic cost: `J_c(π) ≤ d`, with `d = 2` cost-steps per episode.
Episode costs are the sum of the per-step cost `c_t ∈ {0, 1}`.

- **Primal (actor) loss:** `[α log π − Q_r + λ Q_c] / (1 + λ)`
- **Dual update:** projected gradient ascent once per episode, `λ ← max(0, λ + η(Ĵ_c − d))`

The update's sign is correct: λ grows while the constraint is violated. The limit `d` and the
estimate `Ĵ_c` are both episodic sums, so their units match.

Is the constraint feasible? Yes:

- every filtered method reaches 0 cost per episode;
- unfiltered SAC itself reaches about 2 per episode by 50k steps.

## v1: per-episode dual step, η = 0.02, no cap (`runs/sac_lag_v1_uncapped/`)

**Symptoms:**

- λ grew without bound, reaching about 90–100 by 60k steps;
- return stayed near 0 and success near 0%;
- evaluation collision rate was about 0.33, which is *no better* than SAC (0.28).

## v2: η = 0.005, 10-episode cost average, no updates during warm-up, cap λ ≤ 20 (`runs/sac_lag_v2_capped/`)

**Result:** the cap was binding for the whole second half of every seed (λ = 20). Episode cost stayed at 15–35 and success at about 5%.

**Conclusion:** the cap only hid the symptom. A stronger penalty did not lower cost, so the cause was
not the size of λ. It was the quality of the cost signal.

## Diagnosis (`runs/saclag_diag/`, `scripts/diagnose_cost_critic.py`)

**Controlled runs** (30k steps each):

- `λ ≡ 0` (`--lambda-lr 0`) behaved like SAC: evaluation return 16.2 at 30k steps, vs SAC's 15.7 (mean of 3 seeds: 16.7 / 14.7 / 15.6). This rules out bugs in the shared code.
- Combining the twin cost critics by `max` or by `mean` made no difference.

**Calibration of the cost critic.** `Q_c(s, π(s))` was compared with the Monte-Carlo discounted cost-to-go on the policy's own rollouts:

| Run | mean `Q_c` | mean MC cost-to-go | inside obstacles: `Q_c` vs MC | corr |
|---|---|---|---|---|
| v2 seeds 0–2 | −9.9 / −4.5 / −7.5 | 8.9 / 0.9 / 5.6 | −10 vs 44 | ≈ 0 |
| diagnostic, `max` target | −1.6 / −3.5 | 3.4 / 8.2 | ≈ −3 vs 30–51 | ≈ 0 |
| diagnostic, `λ ≡ 0` | +7.9 | 0.15 | +10.6 vs 3.3 | 0.08 |

**Root cause.** The cost critic predicted **negative** cost-to-go, which is impossible because costs are
never negative. The mechanism has three steps:

1. The actor minimises `λ·Q_c`, so it seeks out actions where the critic wrongly extrapolates to low values.
2. The cost target bootstraps on exactly those actions, `a' ~ π(s')`, so the error compounds.
3. The penalty term therefore carried no information about real risk, yet it took up more and more of the actor's objective as λ grew.

This is the cost-side mirror image of the familiar Q-value overestimation. The `λ ≡ 0` control
confirms it: without pressure from the actor, `Q_c` stayed positive.

## v3 (current): range-constrained cost critic, no cap (`runs/pilot/sac_lag/`)

- `Q_c` has a softplus output, so it is never negative.
- The cost target is clamped to `[0, 1/(1−γ_c)]`, the true range of the discounted cost.
- The pessimistic `max` over the twin cost critics is kept.
- **The λ cap is removed** (`λ_max = ∞`), so any instability can no longer be hidden.
- The dual-update settings from v2 are kept: η = 0.005, a 10-episode average, and no updates during warm-up.

Results are reported in the pilot analysis. If λ still diverges with a calibrated critic, that will be
reported as the baseline's real behaviour, not tuned away.

### v3 result (pilot, 3 seeds × 60k steps)

**Still not a valid baseline.**

| | Value |
|---|---|
| Final return | 2.0 ± 3.2 |
| Success | 0.03 |
| Evaluation collision rate | 0.22 |
| Episode cost, last 50 episodes | 14.6–20.3 (limit 2) |
| λ at the end (no cap) | 16.5 / 23.0 / 18.8, still rising |

The range constraint removed the *negative* cost predictions. However, the mean `Q_c(s, π(s))` now
sits at about 0.1, near the softplus floor, while the true cost-to-go is about 9. The actor still drives
the cost critic into a region where it underestimates, so the penalty still carries little signal.

Candidate next steps, none of which has been run yet:

- **Conservative cost critic:** an ensemble taking the upper quantile, or CQL-style regularisation on actions from the policy.
- **PID-Lagrangian multiplier** (Stooke et al., 2020).
- **Validate against a reference implementation** such as OmniSafe's SAC-Lag on the same environment, to separate an implementation problem from a real difficulty of this task.

Until one of these works, SAC-Lagrangian results should be reported as **"did not learn in our setup"**, not used as a performance baseline.

### v4: PID Lagrangian (Stooke et al., 2020) + 5-member ensemble cost critic with UCB penalty (pilot, 3 seeds; `runs/saclag_v4/`)

**Also failed.**

| | Value |
|---|---|
| Final return | 2.1 ± 3.0 |
| Success | 0.03 |
| Evaluation collision rate | 0.23 |
| Episode cost, last 50 episodes | 10.9–17.3 (limit 2) |
| λ at the end | 16–21 |

Critic calibration (`results/saclag_v4/critic_calibration.txt`): the ensemble UCB is less degenerate than v3 (correlation with Monte-Carlo cost-to-go up to 0.46). However, it still underestimates by about 6× (mean Q_c 0.5–0.8 vs MC 3.0–4.5), and badly inside obstacles (0.4–2.0 vs 36–46).

**Conclusion after four versions:** our SAC-Lagrangian does not learn on this task. The remaining step is to validate against a reference implementation (OmniSafe SAC-Lag / PPO-Lag). That would separate an implementation problem from a genuine difficulty of the task: non-terminating episodes with sticky in-obstacle costs. Until then it is reported as a failed baseline.

## Reference implementations: OmniSafe 0.5.0 (`results/omnisafe/`, 3 seeds)

These runs use OmniSafe's own defaults, with the cost limit set to 2 on our task (the same as ours) and its standard 25 on Safety-Gymnasium. The table shows the training-episode mean over the last 10% of epochs.

| Task | Algorithm | Steps | Return | Cost / episode (limit) |
|---|---|---|---|---|
| ours, gain | **PPOLag** | 300k | **23.0** | **0.8–1.0 (2), satisfied on every seed** |
| ours, nominal | PPOLag | 300k | 8.6 (1.1–18.4) | 5.5–12.7 (2), not converged |
| ours, gain / nominal | SACLag | 60k | 9.8 / 7.9 | 18.5 / 22.0 (2) |
| SafetyPointGoal1 | SACLag | 200k | 24.9 | 55 (25) |
| SafetyPointGoal1 | PPOLag | 500k | 8.4 | 67 (25) |

**Caveat on SACLag.** OmniSafe's SACLag defaults do not update the multiplier until after `warmup_epochs = 100`, which is 200k steps. Its λ therefore stayed at 0.00 in every run above: those runs are effectively *unconstrained* SAC and say nothing about Lagrangian SAC.

A single, stated, budget-adjusted configuration is running: warm-up of 10% of the budget and `lambda_lr = 0.01`, on our task at 60k and 300k steps, written to `results/omnisafe_adjusted/`.

**Reading.**

- A reference on-policy Lagrangian method (PPOLag) *can* satisfy the constraint on our task, in `gain`, with 5× the filters' budget.
- Reference methods do not satisfy the constraints at budgets matched to the filters, and none does on SafetyPointGoal1 at 500k steps.
- Our SAC-Lagrangian failure therefore looks at least partly specific to off-policy Lagrangian SAC at small budgets, not to the task.

### Budget-adjusted OmniSafe SACLag: the decisive check (3 seeds; `results/omnisafe_adjusted*/summary.csv`)

There was one stated change from OmniSafe's defaults: warm-up for 10% of the budget and `lambda_lr = 0.01`. Nothing else was changed.

The seed-0 runs first collided: OmniSafe names run folders by seed and a 1-second timestamp, so concurrent runs shared a log. Those runs were archived in `results/archive/omnisafe_adjusted_seed0_collided/` and rerun with one log directory per budget.

| Task | Steps | Return | Cost / episode (limit 2) | Final λ |
|---|---|---|---|---|
| ours, gain | 60k | −0.6 | 16.6 (13.5–19.3) | 465 |
| ours, gain | 300k | 2.7 | 25.0 (17.3–30.1) | 2,520 |
| ours, nominal | 60k | −0.4 | 21.7 (18.1–24.8) | 468 |
| ours, nominal | 300k | −0.6 | 19.0 (15.5–21.7) | 2,514 |

**Conclusion.**

- The reference off-policy Lagrangian SAC reproduces our failure exactly. λ explodes, return collapses to about 0 (SAC: about 22), and the cost is not reduced.
- Two independent implementations fail identically, so the failure is a property of **off-policy Lagrangian SAC on this task**, not a bug in our code. The likely cause is "sticky" costs: in-obstacle cost accrues on every step of a non-terminating episode.
- The reference **on-policy PPOLag does learn in `gain`** (cost 0.9 ≤ 2, return 23) with 300k steps, but not in `nominal` at that budget.

**For the paper:** report SAC-Lag as failing in both implementations, and use **PPOLag (OmniSafe)** as the working constrained-RL reference, with its larger data budget stated.
