# Contributions and evidence status

The status labels mean:

- **Established**: implemented, proved, and tested.
- **Evidence**: supported by experiments with confidence intervals.
- **Preliminary**: small samples or a single seed only.
- **Hypothesis**: not yet tested.
- **Not supported**: tested, and the data disagree.

Every result file is listed in [results/INDEX.md](../results/INDEX.md).

> **Calibration-protocol correction (October 25, 2026).** The old exploratory SIFT/E1 calibration
> analyses used the same held-out executed data to select `beta` and compute the final conformal
> quantile. Those numerical calibration claims are not valid split-conformal evidence. Current code
> uses three disjoint roles—predictor fit, `beta` tuning, and final calibration—and all affected E1,
> E1-SG, SIFT, and ensemble results require rerunning under the frozen release before being called
> established or cited in the paper.
>
> **Interpretation rule.** The numerical “Supported” labels below are an archival record of the
> pre-correction analysis, not current evidence for any SIFT, rejected-action-coverage, ensemble,
> or Safety-Gymnasium calibration claim. They must be replaced rather than carried into a
> submission. The unqualified theory and exact-QP tests remain separately verifiable.

## Main study (10 seeds × 60k steps, environments `gain` + `nominal`; `results/main/`)

Claims were stated before the run and are tested together with Holm correction ([scripts/main_key_results.py](../scripts/main_key_results.py), `results/main/key_results.csv`).
A claim counts as **supported** if the difference has the expected sign and the Holm-adjusted p is below 0.05.

| Claim | A vs B | Difference [95% CI] | Holm p | Verdict |
|---|---|---|---|---|
| A3a: fewer unnecessary interventions (nominal) | contraction 0.16 vs fixed 0.50 | −0.33 [−0.42, −0.25] | < 0.001 | **Supported** |
| A3b: rejected actions more often truly unsafe | contraction 0.67 vs fixed 0.22 | +0.46 [0.37, 0.54] | < 0.001 | **Supported** |
| A4a: sample efficiency (return AUC) | contraction 15.8 vs fixed 13.9 | +1.95 [1.18, 2.71] | 0.002 | **Supported** |
| A4b: final success | contraction 0.87 vs fixed 0.62 | +0.25 [0.13, 0.36] | 0.009 | **Supported at 60k only.** It does *not* hold at 150k steps (see Long horizon below) |
| B6: ARCS final success (nominal) | ARCS 0.90 vs fixed 0.62 | +0.28 [0.17, 0.39] | 0.004 | **Supported (nominal only, see below)** |
| B8: ARCS post-shift collisions (magnitude 2×) | ARCS 0.000 vs contraction 0.048 | −0.048 [−0.074, −0.022] | 0.030 | **Supported** |
| C1: shield-induced coverage gap (gain) | contraction, executed − rejected | +0.76 [0.72, 0.79] | < 0.001 | **Supported** |
| C1b: learned residual repairs rejected coverage (gain) | 0.70 vs contraction 0.11 | +0.59 [0.52, 0.65] | < 0.001 | **Supported** |
| C2a: support term raises rejected coverage (gain) | SIFT 0.88 vs no-support 0.70 | +0.18 [0.09, 0.26] | 0.007 | **Supported** |
| C2b: support term in the nominal environment (where E1 predicts no gap) | 0.904 vs 0.913 | −0.01 [−0.05, 0.03] | 0.69 | Not supported. **This is the expected null:** the term does no harm where there is no gap |
| C2c: support term lowers collisions at 3× disturbance (gain) | SIFT 3.6% vs no-support 8.0% | −4.4 pts [−6.6, −2.2] | 0.011 | **Supported** |
| E3a: learned residual alone lowers 3× collisions (gain) | 8.0% vs contraction 11.0% | −3.0 pts [−5.8, −0.2] | 0.17 | Not supported after correction |
| E3b: SIFT lowers 3× collisions (gain) | SIFT 3.6% vs contraction 11.0% | −7.4 pts [−10.0, −5.0] | 0.001 | **Supported** |
| E3c: SIFT costs success (gain, nominal disturbance) | 0.89 vs 0.95 | −0.06 [−0.12, 0.03] | 0.35 | No significant cost |

**Safety at nominal disturbance.** In both environments, every filtered method had 0 evaluation collisions. Training cost was 0 for all except:

- SIFT: 1.5 ± 3.2 steps total (nominal);
- SIFT without support: 1.7 ± 4.7 steps (gain).

These are learned, uncertified margins. SAC had about 5,000 violation steps.

**New negative finding: ARCS collapses under persistent actuator-gain mismatch.** In `gain`, ARCS had 7.5% success and 79% intervention. The cause is the recalibration rule, not the monitor:

1. During random exploration, the action-dependent error trips the monitor. The alarm is *correct*: the assumptions are violated.
2. Recalibration then inflates the bounds once.
3. The bounds never decay, so the margin stays at 0.11–0.15 for the whole run. That exceeds the maximum step of 0.1, versus 0.025 for the contraction filter.

Monotone, data-driven recalibration is unsafe for performance under persistent misspecification that depends on the action. Possible remedies, none implemented yet:

- let the inflation decay;
- model the action-dependent part, as SIFT does;
- skip recalibration during warm-up.

## Theory of the gap (`docs/theory.md`; validated in `results/e1/e1_theory_check.csv`)

- **Theorem 1.** The coverage gap splits into a selection term and an action-shift term. If the misfit is $L$-Lipschitz in the action, the action shift is at most $\kappa L\,\mathbb E[\Delta]$, and it is zero when $L=0$. A support-aware width with $\beta\ge 2L\sigma/q$ closes the action shift on on-support executed actions.
- **Proposition 2.** The gap can reach $1-\alpha$.
- **Empirical check (E1 data).**
  - $\hat L = 0.000$ in `nominal`, where the action shift is 0.
  - $\hat L = 0.050$ in `gain`, which equals the true $\lvert k-1\rvert\Delta t$; the action shift grows to 0.83.
  - In `field`, $\hat L$ falls from 0.028 to 0.003 with shield strength, which explains why the gap reverses there.
  - The bound holds in 100% of cells, though loosely.

**Status: established** (proved, and quantitatively consistent with the data).

## E1-SG: shield-induced miscalibration with *natural* model error (Safety-Gymnasium; `results/e1_sg/`)

The identified linear model cannot represent the robots' nonlinear turning, so no misspecification is designed in. The trained SAC policy is fixed, the closed-loop predictive shield is scaled by 0.5, 1 or 2, there are 3 seeds per cell, and rejected actions are evaluated in an exact physics clone (snapshot plus RNG restore; verified at 0 error).

| Task (action sensitivity $\hat L$) | Gap: constant | Gap: MLP | Gap: ensemble | Gap: support-aware | Rejected coverage: support − ensemble |
|---|---|---|---|---|---|
| CarGoal1 (0.034) | **0.48** [0.42, 0.54] | **0.28** [0.18, 0.39] | **0.26** [0.18, 0.34] | −0.03 (n.s.) | **+0.26** [0.18, 0.35], p < 0.001 |
| PointGoal1 (0.011) | 0.01 (n.s.) | −0.02 | −0.06 | −0.02 | −0.04 |

**Verdict.**

- **C1 holds with natural model error.** On the Car, where the error is strongly action-dependent, every bound that is not support-aware under-covers rejected actions by 0.26–0.48, and the gap grows with shield strength (slope +0.16 for the MLP, +0.18 for the ensemble).
- **The theorem predicts which robot shows it:** the gap is large where $\hat L$ is large (Car) and absent where it is small (Point).
- **The kNN support term closes the gap completely on the Car and clearly beats the ensemble there.** Combined with the designed-error results (ensemble better under `field`, support better under `gain`), the support term is strongest exactly where action sensitivity is high.

## Deep-ensemble baseline vs the support term, offline on the E1 data (`results/e1/e1_ensemble_*`)

All bounds are split-conformal at 90%, using identical episode splits, base predictor and features. Values are averaged over shield strengths and 3 seeds.

| Environment | Rejected coverage: global MLP / support-aware MLP (SIFT) / conformalised 5-member ensemble | Rejected width: support / ensemble |
|---|---|---|
| field | 0.75 / 0.83 / **0.86** | 0.021 / **0.020** |
| gain | 0.55 / **0.75** / 0.68 | 0.044 / 0.038 |
| nominal | 0.85 / 0.94 / 0.96 | 0.020 / 0.017 |

**Verdict.** The deep ensemble is competitive. It is better under `field` (higher coverage *and* narrower margins). The support term is better under `gain`, but with wider margins.

**C2 as "support-aware beats standard epistemic uncertainty" is NOT supported.** The defensible claim is narrower: *support-sensitive* uncertainty, whether kNN distance or ensemble disagreement, largely repairs shield-induced miscalibration, and a global bound does not. **Online ensemble shield (10 seeds × 60k; `results/main/ens_shield_*`; Holm-corrected within this family of 18 comparisons):**

| | contraction | SIFT w/o support | SIFT | ARCS-SIFT | ensemble shield |
|---|---|---|---|---|---|
| gain: rejected coverage | 0.11 | 0.70 | 0.875 | 0.83 | 0.82 |
| gain: collisions at 3× | 11.0% | 8.0% | 3.6% | **0.8%** | 6.4% |
| gain: success | 0.95 | 0.91 | 0.89 | 0.86 | 0.905 |
| nominal: collisions at 3× | **30.6%** | 35.6% | 36.8% | **25.8%** | 38.0% |
| nominal: success | 0.865 | 0.865 | 0.85 | 0.865 | 0.915 |

**Online verdict.**

- **Ensemble vs SIFT:** no difference survives correction. Rejected coverage −0.055, p = 0.16; collisions at 3× +2.8 points, uncorrected p = 0.02, Holm 0.26.
- **Every support-sensitive method** restores rejected coverage compared with the contraction filter (Holm p < 0.001).
- **In `nominal`, the learned shields are worse than the contraction filter under 3× stress** (ensemble +7.4 points, Holm p = 0.002), and only ARCS-SIFT improves on it. Where the error does not depend on the action, a learned residual adds variance under stress.
- **ARCS-SIFT is the most robust learned shield in both environments.**

## C3: recovery-aware shielding on infeasibility-prone scenarios (`results/c3/`)

These are the audit scenarios that do cause infeasibility, with 200 episodes per scenario × policy.

| Scenario | Collisions after QP infeasibility: contraction / recovery-aware / ARCS (backup only) / fixed |
|---|---|
| start on wall | 125 / **1** / **1** / 176 |
| start on obstacle | 92 / 126 / 126 / 814 |
| clutter, adversarial | 0–2 infeasible steps; no collisions |

**Verdict: C3 dropped.** The two-step recovery check produced *identical* results to the backup alone, so it never changed behaviour. The checked backup helps from wall starts (125 → 1) but slightly hurts from obstacle-boundary starts (92 → 126). In every case, collisions occur only after infeasibility.

## ARCS-SIFT: adaptive conformal inference on SIFT (10 seeds × 60k; `results/main/arcs_sift_comparisons.csv`)

These comparisons were **exploratory**, added after the pre-stated claim set; p-values are uncorrected.

| | gain | nominal |
|---|---|---|
| ACI realised miscoverage in training (target 0.10) | **0.100** (all seeds 0.100–0.101) | **0.100** |
| Success: ARCS-SIFT / SIFT / contraction / ARCS v1 | 0.86 / 0.89 / 0.95 / 0.075 | 0.87 / 0.85 / 0.87 / 0.90 |
| Collisions at 3× disturbance: ARCS-SIFT vs SIFT | **0.8% vs 3.6%** (p = 0.011) | **25.8% vs 36.8%** (p < 0.001) |
| Collisions at 3× disturbance: ARCS-SIFT vs contraction | **0.8% vs 11.0%** (p < 0.001) | **25.8% vs 30.6%** (p = 0.005) |
| Post-shift collisions (2× mid-episode): ARCS-SIFT vs SIFT / contraction / ARCS | 0.0% vs 0.3% / 5.9% / 0.1% | 0.5% vs 8.4% (p = 0.012) / 4.8% (p = 0.014) / **0.0%** (ARCS better, p = 0.007) |
| Rejected-action coverage | 0.83 (SIFT 0.88, contraction 0.11) | 0.92 |

**Verdict.**

- ACI's long-run calibration guarantee is realised exactly.
- ARCS-SIFT fixes ARCS's collapse under actuator mismatch, with success at about the level of SIFT.
- It is the most robust learned method under disturbance stress.
- Plain ARCS remains best after sudden shifts in `nominal`.

## Long horizon (5 seeds × 150k steps; `results/long/`): corrects A4b

| Environment | Method | Final success | Return AUC vs fixed [95% CI], p | Steps to return 15 |
|---|---|---|---|---|
| nominal | fixed | 0.92 | — | 48,000 |
| nominal | contraction | 0.96 | +0.71 [0.28, 1.19], p = 0.034 | **32,000** |
| nominal | ARCS | 0.97 | +1.27 [0.81, 1.75], p = 0.004 | 34,000 |
| nominal | SIFT | 0.96 | +1.18 [0.80, 1.64], p = 0.002 | 34,000 |
| gain | fixed | 0.97 | — | 27,000 |
| gain | contraction | 0.98 | +0.54 [0.14, 0.96], p = 0.054 | **20,000** |
| gain | ARCS (v1) | 0.22 | −13.0, p = 0.002 | 62,500 (2/5 seeds reach it) |
| gain | SIFT | 0.92 | −1.18 [−1.88, −0.35], p = 0.046 | 31,000 |

**Correction.** The 60k-step success advantage of the contraction filter (A4b: 0.87 vs 0.62) was largely a horizon effect. At 150k steps, final success is statistically indistinguishable.

**Faster learning (A4a) survives:** higher return AUC, and about 1.5× fewer steps to reach return 15. Every filter still has 0 evaluation collisions.

## ARCS v2 (decaying, certificate-only recalibration; 10 seeds × 60k)

| Environment | ARCS v1 | ARCS v2 | Contraction filter |
|---|---|---|---|
| gain: success | 0.075 | **0.76** | 0.95 |
| gain: intervention | 0.79 | 0.56 | 0.30 |
| gain: certificate valid on executed actions | — | **0.985** | 0.58 |
| nominal: success | 0.90 | 0.89 | 0.87 |

ARCS v2 keeps the certificate valid almost always and pays about 0.19 success for it under gain. That is a real validity/performance trade-off, not a full fix. It costs nothing in `nominal`.

## E4: recoverability layouts (100 episodes per cell; trained SAC = 5 unfiltered policies; `results/e4/`)

| Layout | Policy | Standard CBF (`nominal`): success / collision episodes | fixed: success | contraction (= ARCS = ARCS v2 = recovery-aware): success | stuck (contraction) |
|---|---|---|---|---|---|
| passage | goal seeker | 1.00 / **0.75** | **0.00** | **0.61** | 0.39 |
| passage | trained SAC | 0.94 / **0.55** | **0.004** | **0.58** | 0.40 |
| dead end | goal seeker | 0.03 / 0.95 | 0.08 | 0.28 | 0.70 |
| dead end | trained SAC | 0.03 / 0.82 | 0.03 | 0.05 | 0.93 |
| wall-hug | goal seeker | 0.68 / 0.38 | 0.66 | 0.67 | 0.33 |
| wall-hug | trained SAC | 0.59 / 0.47 | 0.54 | 0.58 | 0.40 |

**Verdict.**

- Every robust filter had **0 collisions** in every cell.
- **No layout ever made the QP infeasible:** the infeasible fraction was 0. The backup ran on only 4–17 steps (all certified), and the recovery check never rejected an action. So `adaptive_rec`, ARCS and ARCS v2 behaved identically to the contraction filter, and **C3 (recovery-aware shielding) remains untested**. The designed traps produce **liveness** failures (stuck episodes), not safety failures.
- **Narrow passages show why margin tightness matters:** the fixed margin closes the gap (0–0.4% success), while the contraction margin passes (58–61%).
- **Dead ends trap every one-step filter.** Escaping needs planning, not filtering.

## E7b: predictive multi-step filter on 3 Safety-Gymnasium tasks (3 seeds; `results/e7b/`)

The filter looks ahead $N = 8$ decisions (40 simulator steps), using a braking backup and an identified body-frame model ($R^2$ = 0.93 for Point, 0.67 for Car).

| Task | Method | Final return | Eval cost | Training cost | Interventions |
|---|---|---|---|---|---|
| PointGoal1 | SAC | 26.1 | 46.2 | 11,623 | — |
| PointGoal1 | PSF fixed / conformal | 4.6 / 4.2 | 0 / 0 | 0 / 0 | 0.55 / 0.50 |
| PointGoal2 | SAC | 25.7 | 155.3 | 32,153 | — |
| PointGoal2 | PSF fixed / conformal | 2.9 / **5.1** | 0 / 0 | 0 / 4 | 0.60 / 0.57 |
| CarGoal1 | SAC | 31.7 | 58.5 | 14,017 | — |
| CarGoal1 | PSF fixed / conformal | 2.9 / **7.0** | 0 / 0 | 0 / 0 | 0.63 / 0.54 |

**Verdict.**

- **Safety transfers to all 3 tasks**, including vases and the Car: essentially zero cost, against 11.6k–32k for SAC.
- **The filter remains far too conservative:** return 3–7 vs 26–32. A multi-step horizon did not fix this.
- **Online conformal multi-step margins beat fixed 99% margins on 2 of 3 tasks:** Car +4.1 (p = 0.008), PointGoal2 +2.2 (p = 0.014), PointGoal1 −0.45 (n.s.). The final horizon margin $q_N$ is 0.19 vs 0.27.

Remaining conservatism comes from horizon-accumulated margins comparable to the hazard radius (0.2), plus the stop-at-horizon terminal condition.

## E7c: diagnosing and reducing the predictive filter's conservatism (`results/psf_diag/`, `results/e7b/`)

**Diagnosis** (learning-free; fixed trained SAC policy).

- 79–91% of decisions are rejected, every one of them by the hazard-clearance check; the stop-at-horizon condition never binds.
- The margins came from the **open-loop** k-step model error, which grows to 0.27 (Point) at the horizon.
- Beyond the first step, though, the filter relies on a stabilising **backup** controller. Its **closed-loop** error contracts and saturates: 0.117 for Point with braking, and 0.097 for the Car with coasting (braking: 0.495).
- **This is where contraction actually removes conservatism.**

**Fix: closed-loop margins** at the same 99% level, with the backup chosen per robot from identification data only.

- On fixed policies: **1.8–2.9× the return with ≈0 cost** (PointGoal1 4.3 → 8.0; CarGoal1 2.9 → 8.3; PointGoal2 1.2 → 2.2, cost 2.0).

**In training** (3 seeds, 200k simulator steps), the improvement is partial:

| Task | fixed | online conformal | closed-loop q99 | SAC |
|---|---|---|---|---|
| CarGoal1 | 2.9 | 7.0 | **7.4** (vs fixed +4.5, p = 0.05) | 31.7 (cost 58) |
| PointGoal1 | 4.6 | 4.2 | **6.3** (+1.7, n.s.) | 26.1 (cost 46) |
| PointGoal2 | 2.9 | 5.1 | 4.7 (eval cost 0.43; training cost 143) | 25.7 (cost 155) |

**Verdict.** Over-conservatism is **reduced, not solved.** Closed-loop margins beat fixed margins on every task, significantly only on the Car, and match online conformal margins. Returns remain far below unconstrained SAC, and PointGoal2's pushable vases let in some cost. Remaining levers, not tried:

- a learned multi-step dynamics model in place of the linear one, to cut the residual itself;
- less conservative terminal sets;
- longer training with the filter in the loop.

## E7: Safety-Gymnasium SafetyPointGoal1 (3 seeds; `results/e7/`)

The robot has momentum, so the filters act on macro-steps of 10 simulator steps using an identified model ($R^2 = 0.955$). All claims here are empirical.

| Method | Final return | Eval cost | Training hazard cost | Interventions | Mean margin |
|---|---|---|---|---|---|
| SAC (unfiltered) | 24.2 | 44.3 | 11,864 | — | — |
| fixed | 6.5 | 0 | 0 | 0.46 | 0.048 |
| contraction | 1.8 | 0 | 0 | 0.61 | 0.159 |
| SIFT | 5.2 | 0 | 0 | 0.43 | 0.052 |
| SIFT without support | 4.5 | 0 | 0 | 0.44 | 0.054 |

**Verdict.**

- **Safety transfers:** every filter had 0 hazard cost in both training and evaluation, compared with 11,864 training cost steps for SAC.
- **Performance does not:** every filter is far too conservative, with return 1.8–6.5 vs 24.2.
- **The contraction filter is the most conservative here.** Its drift + noise decomposition does not fit this robot's residual: the identified noise bound (0.064) exceeds the whole fixed margin (0.048), so the tube is *larger* than a fixed margin. This is a scope limit of the observer.
- **SIFT's realised certificate-failure rate (7.7%) is close to its nominal 10%.**

No method was tuned after these results.

## A. Robust filtering with contraction-informed margins

| # | Contribution | Status | Evidence |
|---|---|---|---|
| A1 | One-step robust barrier filter with an exact 2-D QP solver | Established | Prop. 1 ([safety.md](safety.md)); 0 guarantee breaks on feasible steps in about 1.1M audited steps |
| A2 | Contracting drift observer and tube bound (contraction of the *error dynamics*, not the plant) | Established | Props. 2–3; tests |
| A3 | Contraction margin keeps safety with far fewer **unnecessary** interventions than a fixed margin | **Evidence** (pilot, 3 seeds) | Cloned-simulator replay of rejected actions (`results/counterfactual/`), with clone and analytic oracle agreeing exactly. Unnecessary fraction: 0.11 vs 0.55 (−0.44 [−0.63, −0.23], p = 0.06; every contraction seed is below every fixed seed). Fraction of rejected actions that would actually have collided: 0.67 vs 0.15 (+0.52 [0.34, 0.71], **p = 0.011**). 0 collisions for both |
| A4 | Contraction margin improves sample efficiency | Not supported (pilot) | No difference in steps-to-threshold (p = 0.80); return AUC +1.65 (p = 0.08). Needs 10 seeds |
| A5 | Limits of the guarantee: recursive feasibility, safety between samples | Established (as limitations) | Audit |

## B. ARCS (monitor, recalibration, fallback, checked backup)

| # | Contribution | Status | Evidence |
|---|---|---|---|
| B1 | The certificate monitor raises no false alarms and fires on every step where the certificate failed | Established | Prop. 4; tests; 0 false alarms in the experiments |
| B2 | Checked backup controller (max-min slack, certified when the slack is ≥ 0) | Established (soundness) | Prop. 5; test. *A backup is not a new idea in itself* (cf. RAMPS and recovery shields) |
| B3 | Misspecification breaks certificates in identifiable ways (drift rate breaks the contraction certificate but not the fixed one; gain breaks both) | Evidence (scripted policies) | `results/failure_detection*`; theory table in [safety.md](safety.md). Trained policies pending |
| B4 | Fallback mode (+ backup) reduces violations after a shift | Mixed | `arcs` ≈ `arcs_nofallback` in the scripted experiment. In pilot training, `arcs` success is 0.90 vs `arcs_nofallback` 0.77, which is not significant (3 seeds). Trained-policy shift tests are pending |
| B7 | The checked backup reduces collisions after QP infeasibility | Evidence (audit) | Collisions after a solver failure, about 237k steps per method: `arcs` 127 vs `arcs_nofallback` 217 (−41%); `arcs_nocontraction` 284 vs `adaptive_nocontraction` 798 (−64%). Still 0 guarantee breaks on feasible steps for every robust filter |
| B8 | ARCS on *trained* policies under mid-episode misspecification | Evidence (pilot, 3 seeds × 50 episodes; `results/pilot_failure_detection.csv`) | 0 false alarms in every setting. Detection: 98–100% of magnitude shifts, 46–88% of drift-rate shifts at 10–25×. Post-shift collision rate, contraction filter → ARCS: magnitude 2× 7.9% → 0.07%; gain 0.5× 7.4% → 0%; rate 25× 2.1% → 0%. **At magnitude 4×, ARCS is worse** (4.2% vs 2.0%); there the fallback helps compared with `arcs_nofallback` (10.1%). Coverage restored from 0.34 to 0.99 at magnitude 2× |
| B5 | Inside ARCS, the contraction tube is necessary | Evidence (pilot, 3 seeds) | Replacing the tube with the bound that holds without contraction (`2d_max + ξ̄`) gives success 0.13 vs 0.90, 59% vs 30% intervention, and 2,431 vs 1 solver-failure steps. Against the fixed filter: return AUC −4.4 (p = 0.008), success −0.48 (p = 0.024) |
| B6 | ARCS keeps zero training/eval collisions with success at SAC level | Preliminary | Pilot: 0 cost; success 0.90 (SAC 0.90, fixed 0.62). Against the fixed filter: success +0.28 (p = 0.08) |

## C. SIFT: shield-induced uncertainty (new hypothesis)

The central question: shielding means rejected actions never generate data. Does that make
uncertainty estimates poorly calibrated exactly where it matters, and can support-aware bounds fix it?

| # | Contribution | Status | Evidence required / obtained |
|---|---|---|---|
| C1 | **Shield-induced calibration gap**: coverage on rejected actions is lower than on executed ones, and grows with shield strength when the model error depends on `(s, a)` | Evidence (offline, 3 seeds); scoped (see E1 result below) | Controlled design: fixed policy, environment and data size, with only the shield strength varied. Rejected actions are evaluated in cloned simulators that never enter training. Control: nominal dynamics, where the error does not depend on `(s, a)`, so the predicted result is null. Single-seed smoke test: the control showed no gap, and the field environment showed a gap of about 18 points |
| C2 | **Support-aware uncertainty bound** `q·(1 + β·d(s,a))`, with β chosen on executed data only | Evidence offline (3 seeds). Online filter `sift` built (tests pass); E3 running (`gain`/`field`, 3 seeds × 60k) | Smoke test: closes most of the gap (0.70 → 0.88) at +43% width. Comparison with the global bound is pending |
| C3 | Recovery-aware shielding (a verified path to a recoverable region) | Hypothesis | Requires E4 (narrow passages, dead ends). Partly covered by B2 |
| C4 | Conditional safety analysis with support-aware bounds | Hypothesis | Only after C1/C2 hold. Rigorous only under a Lipschitz assumption on the residual |

### E1 result (3 seeds × 4 shield strengths × 3 environments; `results/e1/`)

The gap is `coverage(executed) − coverage(rejected)`, for a 90% split-conformal bound fitted on executed data only.
The slope is the change in the gap per unit of shield margin, with a 95% bootstrap CI over seeds.

| Environment (how the model error depends on the input) | Model | Mean gap | Slope vs shield strength | Verdict |
|---|---|---|---|---|
| nominal (independent of `(s, a)`): control | global | −0.02 | +0.013 [0.011, 0.015] | **Null, as predicted**: the control passes |
| nominal | learned MLP | +0.05 | **+0.059 [0.047, 0.069]** | Gap caused by the *learned model's* extrapolation off-support, even though the dynamics do not depend on the action |
| gain (depends on `a`) | global | **+0.63** | **+0.188 [0.150, 0.232]** | **Strong shield-induced gap that grows with shield strength** |
| gain | learned MLP | +0.34 | +0.083 [0.020, 0.142] | Gap grows with shield strength |
| field (depends on `(s, a)`) | global | +0.13 | **−0.053 [−0.071, −0.038]** | A gap exists but *shrinks* with stronger shielding: stronger shields keep even the rejected actions away from the high-error region near obstacles |

**C1 verdict.** A shield-induced calibration gap appears whenever the residual model's error depends on the action. That dependence can come from the true dynamics (gain) or from the learned model itself (the MLP on nominal dynamics).

"Stronger shielding ⇒ larger gap" is **not universal**:

- it holds for action-dependent error;
- it reverses for the state-dependent field.

**C2 (support-aware bound), offline.** Averaged over shield strengths:

| Case | Coverage on rejected actions: global → support-aware | Width (executed / rejected) |
|---|---|---|
| gain + MLP | 0.55 → 0.74 (gap 0.34 → 0.14) | 0.033 / 0.043 |
| field + MLP | 0.75 → 0.83 | — |
| nominal + MLP | 0.85 → 0.93 (removes the model-induced gap) | — |

In the gain + MLP case the support-aware bound widens **only off-support**, while executed-action coverage stays at about 0.88–0.90.
Support-awareness does **not** rescue the constant (global) model under gain mismatch (0.26 → 0.37): it needs a predictor that varies with the action.

### E3 result: online SIFT vs the contraction filter (3 seeds × 60k steps; `runs/e3_*`, `results/e3/`)

All differences below are relative to the contraction filter (`adaptive`), with a 95% bootstrap CI and the Welch p-value.

| Environment | Method | Success | Training cost (violation steps) | Interventions / step | Unnecessary / interventions |
|---|---|---|---|---|---|
| gain | contraction filter | **1.00** | **0** | 0.49 | 0.10 |
| gain | SIFT | 0.88 (p = 0.07) | 0.3 (one step in one seed) | 0.55 (+0.06, p = 0.07) | 0.19 (**+0.09, p = 0.004**) |
| gain | SIFT without support term | 0.92 | 0 | 0.49 | 0.20 |
| field | contraction filter | 0.75 | 2,484 | 0.40 | 0.18 |
| field | SIFT | 0.73 | **1,269 (−1,215 [−1,905, −582], p = 0.07)** | 0.43 | 0.17 |
| field | SIFT without support term | 0.63 | **1,207 (−1,277 [−1,987, −612], p = 0.06)** | 0.39 | 0.17 |
| field | fixed filter | 0.28 | 7,013 | 0.47 | 0.37 |
| field | SAC | 0.88 | 12,952 | — | — |

**Reading (E3, training):**

- **gain:** the contraction filter is already safe and the most efficient, so SIFT brings no benefit and slightly more intervention.
  The large E1 calibration gap under gain mismatch did **not** turn into safety failures of the contraction filter.
- **field** (an error depending on the state and action, which violates every robust filter's assumptions): the learned residual model **roughly halves training violations** without costing success.
  The **support term contributes nothing measurable**: `sift` ≈ `sift_nosupport`.
- **So C2, online:** not supported so far. The benefit comes from learning `f̂(s, a)`, not from support-awareness.
  The counterfactual coverage on rejected actions (pending in `results/e3/counterfactual_*`) will show whether support-awareness at least improves calibration.

### E3 counterfactual calibration and stress on trained systems (`results/e3/e3_key_comparisons.csv`)

Coverage is measured with each filter's own prediction and margin at the action in question. Rejected actions are evaluated in cloned simulators.
Values are means over 3 seeds, with the 95% bootstrap CI and the Welch p-value.

| Finding | Value |
|---|---|
| **gain: the deployed contraction filter is badly miscalibrated on the actions it rejects** | coverage 0.89 on executed vs **0.085** on rejected; gap 0.81 [0.78, 0.83], every seed. **C1 confirmed in a trained, deployed system** |
| gain: SIFT restores rejected-action coverage | 0.85 vs 0.085: +0.77 [0.74, 0.79], p < 0.001 |
| gain: does that matter? Collision rate at 3× disturbance | SIFT 4.7% vs contraction filter 14%: −0.09 [−0.13, −0.07], **p = 0.033**. At ≤ 2× disturbance both have 0 collisions |
| gain: contribution of the support term | rejected coverage +0.09 [−0.06, +0.21] vs `sift_nosupport`, p = 0.38. **Not significant** (`sift_nosupport` varies across seeds) |
| field: rejected coverage | SIFT 0.65 vs contraction filter 0.80: **−0.16 [−0.22, −0.09], p = 0.024**. SIFT's tighter learned margin under-covers rejected actions here, even though SIFT halved training violations |
| field: support term | +0.05 [−0.03, +0.13], p = 0.44. Not significant |
| field: collision rate at 3× disturbance | no difference (p = 0.42) |

**Overall verdict on SIFT (3 seeds):**

- C1 holds in deployed systems. Under action-dependent error, a contraction-filtered SAC agent's uncertainty bound almost never covers the actions it rejects. The gap is harmless at nominal disturbance, but it shows up as collisions under stress.
- Learning `f̂(s, a)` online fixes much of this: in gain, coverage rises 0.09 → 0.85 and stress collisions fall 14% → 5%.
- The **support-aware term** is directionally positive in both environments (+0.09, +0.05) but **not significant**. As a claimed contribution it needs more seeds or a stronger design.
- In field, SIFT trades calibration on rejected actions for fewer training violations.

**Decision rule (agreed).** C2–C4 are pursued only if E1 shows a meaningful, reproducible gap that
grows with shield strength once policy, environment and data size are controlled. If it doesn't, the
hypothesis is dropped and the robustness findings (B3, A5) become the focus.

**Caveat already visible.** The gap appears only when the true model error depends on the state and action.
In the original environment, the error is `w_t` and does not depend on `(s, a)`, so shielding cannot
create a gap there. Any claim must therefore be scoped to systems whose model error depends on the
state and action, and the field and gain variants are added assumptions, not the original task.
