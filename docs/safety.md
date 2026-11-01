# Safety claims: statements, assumptions, proofs, and audit

This document separates what is **proved**, under stated assumptions, from what is only **observed**.
No collisions in the tested episodes is an empirical observation, not a proof.

## Setting

The plant is `p_{t+1} = p_t + Δt·a_t + w_t` with `a_t ∈ [−a_max, a_max]²`.

The safety functions are:

- obstacles: `h_j(p) = ‖p − c_j‖ − ρ_j`, where `ρ_j = r_j + robot radius`;
- walls: `h_w(p) = L − s·p_i`, where `s = ±1` and `i ∈ {x, y}`.

Each `h_k` is **convex** and **1-Lipschitz**.

The filter uses a nominal prediction `p' = p_t + d̂_t` and a margin `m_t`. It solves

```
min ‖a − a_RL‖²   s.t.   h_k(p') + Δt ∇h_k(p')ᵀa ≥ (1−γ) h_k(p_t) + m_t   ∀k,   |a_i| ≤ a_max.     (QP)
```

Let `e_t = p_{t+1} − p_t − Δt·a_t` be the observed model error. The filter's **residual** is
`r_t = e_t − d̂_t`, which is exactly the gap between the true next position and the prediction `p' + Δt·a_t`.

## Assumptions

Only the robust results use these. Each describes the true disturbance `w_t = d_t + ξ_t`.

- **A1:** `‖d_t‖ ≤ d_max`
- **A2:** `‖d_{t+1} − d_t‖ ≤ δ_max`
- **A3:** `‖ξ_t‖ ≤ ξ̄`
- **A4:** the actuator executes `a_t` exactly. Gain mismatch violates this.

## Results

### Proposition 1 (one-step robust invariance)

Suppose the QP at time `t` is feasible and the residual satisfies `‖r_t‖ ≤ m_t`. Then for every `k`,
`h_k(p_{t+1}) ≥ (1−γ) h_k(p_t)`. In particular, `h_k(p_t) ≥ 0` implies `h_k(p_{t+1}) ≥ 0`.

*Proof.*

1. Write `p_{t+1} = p' + Δt·a_t + r_t`.
2. Because `h_k` is 1-Lipschitz, `h_k(p_{t+1}) ≥ h_k(p' + Δt·a_t) − ‖r_t‖`.
3. Because `h_k` is convex, it lies above its tangent: `h_k(p' + Δt·a_t) ≥ h_k(p') + Δt ∇h_k(p')ᵀa_t`.
4. Combining these with the QP constraint gives `h_k(p_{t+1}) ≥ (1−γ)h_k(p_t) + m_t − ‖r_t‖ ≥ (1−γ)h_k(p_t)`. ∎

The proposition makes **no** assumption about the disturbance. It needs only feasibility and the
residual condition `‖r_t‖ ≤ m_t`, which is called the step's *certificate*. Each filter's assumptions
are what make the certificate hold in advance:

| Filter | `d̂_t` | `m_t` | Certificate holds under |
|---|---|---|---|
| fixed | 0 | `d_max + ξ̄` | A1, A3, A4 |
| contraction (`adaptive`) | observer | `B_t + ξ̄` | A1, A2, A3, A4 (Prop. 3) |
| observer, no contraction | observer | `2d_max + ξ̄` | A1, A3, A4 (projection keeps `‖d̂‖ ≤ d_max`) |
| empirical variants | various | data-driven | nothing; no guarantee |

### Proposition 2 (the observer is contracting)

This is the only contraction claim in the project. **The plant itself is not contracting.**

The observer update is `d̂ ↦ Π(d̂ + κ(e − d̂))`, where `Π` is the Euclidean projection onto the ball of radius `d_max`.
For a fixed measurement `e`, this map is a contraction in `d̂` with factor `1 − κ`:
`(1−κ)d̂ + κe` is affine with gain `1−κ`, and `Π` is non-expansive.

Therefore any two observer trajectories driven by the same measurements converge geometrically, at rate `1 − κ`.
This is incremental stability in the contraction-analysis sense. It is tested in `test_observer_is_contracting`.

### Proposition 3 (contraction tube)

Under A1–A4, the estimation error `ε_t = d_t − d̂_t` satisfies `‖ε_t‖ ≤ B_t`, where
`B_{t+1} = (1−κ)B_t + δ_max + κξ̄` and `B_0 = d_max`.

*Proof.*

1. Expanding the update gives `d_{t+1} − (d̂_t + κ(e_t − d̂_t)) = (d_{t+1} − d_t) + (1−κ)ε_t − κξ_t`.
2. The projection `Π` is non-expansive and `d_{t+1}` lies in the ball, so projecting cannot increase the error.
3. Apply the triangle inequality and induct on `t`. ∎

In the limit, `B_t → δ_max/κ + ξ̄`. Under the worst-case bound, the gain `κ` trades the observer's tracking of drift (a larger `κ` follows faster changes) against the amount of noise it passes through.

Because `‖r_t‖ ≤ ‖ε_t‖ + ‖ξ_t‖ ≤ B_t + ξ̄ = m_t`, the contraction filter's certificate holds under A1–A4.

### Proposition 4 (the ARCS monitor is sound and complete for certificate failure)

After each certified-mode step, ARCS checks two inequalities:

- (M1) `‖e_t − d̂_t‖ ≤ B_t + ξ̄`
- (M2) `‖e_t‖ ≤ d_max + ξ̄`

1. **Sound (no false alarms).** Under A1–A4, both inequalities hold. (M1) follows from Prop. 3, and (M2) from A1 + A3.
   So an alarm *proves* that some assumption is violated.
2. **Complete for the certificate.** In certified mode, (M1) is exactly the certificate `‖r_t‖ ≤ m_t`.
   So every step on which the one-step certificate failed raises an alarm on that same step.
3. **Limits.** The check is made *after* the step, so it detects a failed certificate but cannot prevent that step. Assumption violations that leave the certificate intact are not always detected. By Prop. 1, those steps were still safe.

Both parts are tested in `test_arcs_monitor_has_no_false_alarms` and `test_arcs_alarms_on_every_certificate_failure`.

### Proposition 5 (ARCS backup controller: checked one-step safety)

ARCS uses a backup controller when its QP is infeasible. The backup solves

```
max_{a, s}  s   s.t.   h_k(p') + Δt ∇h_k(p')ᵀa − m_t ≥ s   ∀k,   |a_i| ≤ a_max,
```

a linear programme in `(a, s)` with optimum `(a_b, s*)`.

- **If `s* ≥ 0`:** Prop. 1 with `γ = 1` gives `h_k(p_{t+1}) ≥ 0` for every `k`, provided `‖r_t‖ ≤ m_t`. In that case the backup is reported as *certified*.
- **If `s* < 0`:** no action can certify safety for this step. `a_b` is still the action whose worst safety slack is largest, so it is the least unsafe choice, and the step is reported as uncertified.

The backup's safety condition is therefore *checked at every use, not assumed*.
It certifies only that the next state is safe, not the stricter decay condition. That weaker condition
is why it can still certify safety when the decay QP is infeasible. Soundness is tested in
`test_backup_controller_certificate_is_sound`.

### SIFT (no worst-case guarantee)

SIFT's offset `f̂(s,a)` and margin `q·(1 + β·d(s,a))` are fitted to data. Split conformal gives *marginal*
coverage `≥ 1 − α` only for transitions exchangeable with the calibration data, which consists of executed
actions under the same policy and dynamics. Shielding breaks that exchangeability for rejected actions,
which is exactly what E1 measures. Proposition 1 therefore applies to SIFT only on steps where its
margin happens to cover the residual. The audit and the counterfactual coverage report how often that is.

### What is not guaranteed

- **Recursive feasibility.** A feasible step can lead to a state where the QP is infeasible. The audit
  observed this, mainly from starts exactly on a boundary (`h = 0`) and in cluttered layouts. Infeasible
  steps fall back to the least-violating action and are counted as solver failures.
- **Inter-sample safety.** The guarantee holds at sample times. If each step is read as straight-line motion,
  1-Lipschitz continuity bounds the dip between samples by
  `min_{segment} h ≥ min(h_t, h_{t+1}) − ‖p_{t+1} − p_t‖/2`. Removing this dip would require that much extra margin.
- **Safety after ARCS recalibration.** The inflated bounds are fitted to data, so guarantees after an alarm
  are conditional on the new bounds being valid.

## How misspecification breaks each certificate

Each row lists the excess of the residual over the margin that the theory predicts. A failure is
*possible* when this is positive. Whether it occurs depends on the realised disturbance.

| Misspecification | Violated | fixed | contraction / ARCS (certified mode) |
|---|---|---|---|
| magnitude `w → s·w` | A1, A3 | up to `(s−1)(d_max+ξ̄)` | up to `(s−1)(d_max+ξ̄)`, plus an observer transient |
| drift rate `δ → s·δ` | A2 only | **none**: A1 and A3 still hold | steady-state deficit `(s−1)δ_max/κ` |
| actuator gain `a → g·a` | A4 | up to `\|g−1\|·Δt·‖a‖` | same; depends on the action, so the observer cannot absorb it |

Prediction: tighter, adaptive margins depend on more assumptions, so they **trade conservatism for additional failure modes**.
Drift-rate misspecification breaks the contraction certificate but cannot break the fixed one.
The results of [scripts/failure_detection.py](../scripts/failure_detection.py) are summarised below.

## Audit results

[scripts/safety_audit.py](../scripts/safety_audit.py) ran 200 episodes per scenario, method and policy.
Its full output is in `results/safety_audit.csv`.

**Steps where Prop. 1's inequality broke while the QP was feasible:**

- 0 for the fixed, contraction and observer-only filters, in every scenario: random disturbances, adversarial
  worst-case disturbances, starts on an obstacle or a wall, and clutter. This covers about 1.1M steps.
- About 15k for the zero-margin filter. This confirms the audit can detect breaks.

**Solver failures:**

- rare from interior starts (0–212 steps per 200 episodes, up to 832 in clutter);
- frequent from boundary starts (up to 4,126 steps);
- fewer for the contraction filter than for the fixed filter, because its margin is smaller.
  For example, starting on an obstacle with the goal seeker: 436 vs 1,632 steps.

**Collisions:** every collision of a guaranteed filter occurred **after** a solver failure.

**Inter-sample crossings** of the segment between samples happened only after boundary starts: at most 6 per 200 episodes, with depth ≤ 0.0094.
