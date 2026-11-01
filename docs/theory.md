# Theory of shield-induced miscalibration

This note states the gap theorem used in the paper, with full proofs, and maps each part to an experiment.

## Setting

- **Model error.** At state $s$ the observed model error is $e = g(s,a) + \xi$. Here $g$ is the mean error and $\xi$ is exogenous noise, the same for any action taken at that step. This is exactly the cloned-simulator design, in which clones share the RNG state.
- **Score.** A fitted residual model $\hat f$ gives the score $S(s,a)=\lVert e-\hat f(s,a)\rVert = \lVert m(s,a)+\xi\rVert$, where $m=g-\hat f$ is the **misfit**.
- **Width.** A width function $w(s,a)\ge 0$ is calibrated on executed data $\mathcal E$ so that $c_E := P_{\mathcal E}(S\le w)\ge 1-\alpha$.
- **Interventions.** At an intervention, the shield maps the proposed (rejected) action $a_r$ to the executed action $a_e=\Pi_s(a_r)$, with intervention size $\Delta=\lVert a_r-a_e\rVert>0$. $\mathcal I$ denotes the distribution of $(s,a_e,a_r,\xi)$ over intervention steps.

**Coverages and gap.**

- $c_{E\mid I}=P_{\mathcal I}\big(S(s,a_e)\le w(s,a_e)\big)$: executed coverage at intervened states.
- $c_R=P_{\mathcal I}\big(S(s,a_r)\le w(s,a_r)\big)$: rejected coverage.
- The **gap** $\Gamma = c_E - c_R$ decomposes as
  $$\Gamma=\underbrace{(c_E-c_{E\mid I})}_{\text{selection}}+\underbrace{(c_{E\mid I}-c_R)}_{\text{action shift}} .$$

**Assumption A (action-Lipschitz misfit).** For all $s$, $a$ and $a'$: $\lVert m(s,a)-m(s,a')\rVert\le L\,\lVert a-a'\rVert$.

## Identifiability limit

Executed shielded data alone cannot identify rejected-action coverage. If a rejected region has no
executed support, two error functions can agree at every observed executed $(s,a)$ yet differ
arbitrarily in that rejected region. They therefore induce identical executed calibration data but
arbitrarily different rejected coverage. Counterfactual labels, direct exploration, or assumptions
such as action-Lipschitz misfit plus an explicit support relation are needed to make a statement
about rejected actions. This is why the clone is an evaluation instrument, not optional bookkeeping.

### Proposition 0 (selective-feedback non-identifiability)

Let `Z_E` be the support of executed state--action observations. If a rejected point `z_r` is
outside `Z_E` and the residual is otherwise unconstrained, no method using only executed
transitions can return a finite error bound at `z_r` that is uniformly valid over the allowed
environments.

**Proof.** Construct two residual functions that agree on `Z_E`, but set their value at `z_r` to
zero and to an arbitrary vector of norm `M`, respectively. The executed data distributions are
identical, so the method returns the same finite bound in both worlds. Choosing `M` larger than
that bound falsifies it in the second world. This is a standard missing-support argument; the
paper's claim is the shield-specific formulation and its control consequence, not novelty of the
basic impossibility result. $\square$

## Theorem 1

Under Assumption A, for every intervention step, $S(s,a_r)\le S(s,a_e)+L\Delta$. Consequently:

**(a) Constant width $w\equiv q$.** The action-shift term satisfies
$$c_{E\mid I}-c_R\ \le\ P_{\mathcal I}\big(q-L\Delta<S(s,a_e)\le q\big)\ \le\ \kappa\,L\,\mathbb E_{\mathcal I}[\Delta]$$
whenever the law of $S(s,a_e)$ under $\mathcal I$ has density at most $\kappa$ on $[q-L\max\Delta,\,q]$. In particular, if $L=0$, the action shift vanishes and $\Gamma$ equals the selection term.

**(b) Support-aware width $w=q(1+\beta d)$.** Suppose the support distance satisfies $d(s,a_r)\ge \Delta/\sigma-d(s,a_e)$. This holds for a distance to a data set in any metric with $\lVert(s,a)-(s,a')\rVert\ge\lVert a-a'\rVert/\sigma$, by the triangle inequality. If $\beta\ge 2L\sigma/q$, then on the event $E=\{d(s,a_e)\le \Delta/(4\sigma)\}$,
$$S(s,a_e)\le w(s,a_e)\ \Rightarrow\ S(s,a_r)\le w(s,a_r),$$
and hence $c_R\ \ge\ c_{E\mid I}-P_{\mathcal I}(E^c)$.

### Proof

The noise is shared, so
$$S(s,a_r)=\lVert m(s,a_r)+\xi\rVert\le \lVert m(s,a_e)+\xi\rVert+\lVert m(s,a_r)-m(s,a_e)\rVert\le S(s,a_e)+L\Delta .$$

**(a)** The rejected action can be uncovered while the executed one is covered only if $S(s,a_e)\le q<S(s,a_r)\le S(s,a_e)+L\Delta$, that is, only if $S(s,a_e)\in(q-L\Delta,q]$. Conditioning on $\Delta$ and using the density bound gives $\kappa L\Delta$; take the expectation. If $L=0$, then $S(s,a_r)=S(s,a_e)$, so the two coverages coincide.

**(b)** Assume $S_e\le q(1+\beta d_e)$, writing $d_e=d(s,a_e)$ and $d_r=d(s,a_r)$. Then
$$S_r\le q(1+\beta d_e)+L\Delta\qquad\text{and}\qquad w_r=q(1+\beta d_r)\ge q\big(1+\beta(\Delta/\sigma-d_e)\big).$$
So $S_r\le w_r$ holds whenever $q\beta(\Delta/\sigma-2d_e)\ge L\Delta$. On $E$, $\Delta/\sigma-2d_e\ge\Delta/(2\sigma)$, so the condition reduces to $q\beta\Delta/(2\sigma)\ge L\Delta$, which is $\beta\ge 2L\sigma/q$. Therefore $\{S_e\le w_e\}\cap E\subseteq\{S_r\le w_r\}$, and $c_R\ge P(\{S_e\le w_e\}\cap E)\ge c_{E\mid I}-P(E^c)$. $\square$

## Proposition 2 (the gap can be maximal)

For every $\alpha\in(0,1)$ there is a shielded system satisfying Assumption A with $L>0$ for which a constant-width bound calibrated on executed data has $c_E\ge1-\alpha$ but $c_R=0$, so $\Gamma\ge 1-\alpha$.

### Proof

Take scalar actions $a\in[-1,1]$, mean error $g(s,a)=La$, and noise $|\xi|\le\bar\xi$. The shield clips every proposal to $|a_e|\le\varepsilon$, and the model is $\hat f\equiv0$.

- Executed scores satisfy $S_e\le L\varepsilon+\bar\xi$, so any $(1-\alpha)$ quantile has $q\le L\varepsilon+\bar\xi$, and $c_E\ge1-\alpha$.
- A rejected proposal $a_r=1$ has $S_r\ge L-\bar\xi$.
- If $L(1-\varepsilon)>2\bar\xi$, then $S_r>q$ for every rejected action, so $c_R=0$. $\square$

## Mapping to the experiments (E1)

| Regime | Theory | Observed |
|---|---|---|
| `nominal`, constant model ($L=0$) | No action shift; the gap is the selection term only | Gap ≈ 0 (−0.02) |
| `nominal`, learned MLP | $\hat f$ depends on $a$, so $L>0$ comes from the *model*, even though $g$ does not depend on $a$ | Gap grows with shield strength (slope +0.059) |
| `gain` ($g=(k-1)\Delta t\,a$, so $L=\lvert k-1\rvert\Delta t$) | Constant width: action shift up to $\kappa L\,\mathbb E[\Delta]$; larger shields give larger $\Delta$. Prop. 2: can approach $1-\alpha$ | Gap 0.63, slope +0.19. Deployed agents: 0.87 → 0.11 |
| `field` (depends on state, and on action through the mid-step evaluation) | The action shift scales with the *local* $L$ at intervened states. Stronger shields intervene farther from obstacles, where the flow is insensitive to the action, so the effective $L$, and with it the gap, shrinks | Gap shrinks with shield strength (slope −0.053); measured $\hat L$: 0.028 → 0.003 |
| support-aware width | Thm 1(b): $\beta\ge 2L\sigma/q$ closes the action shift on on-support executed actions | gain + MLP: rejected coverage 0.55 → 0.75 |
| ensemble width | Not covered by Thm 1(b), unless ensemble disagreement upper-bounds the action-shift term $L\Delta$ | Competitive in practice (field 0.86, gain 0.68) |

## Empirical validation (`scripts/e1_theory_check.py`, `results/e1/e1_theory_check.csv`)

Constant-width bound, 3 seeds per cell. $\hat L$ is the 95th percentile of $(S_r-S_e)^+/\Delta$.

| Environment | Shield 0 → 3: action shift | $\hat L$ | Selection term | Thm 1(a) bound holds |
|---|---|---|---|---|
| nominal | 0.000 at every strength | **0.000** (theory: $L=0$) | −0.04 … −0.01 | 100% |
| gain | 0.33 → 0.80 → 0.83 → 0.83 | **0.050** (theory: $\lvert k-1\rvert\Delta t=0.050$) | −0.10 … −0.01 | 100% |
| field | 0.20 → 0.26 → 0.11 → 0.04 | 0.028 → 0.003 (falls with shield strength) | ≈ 0 | 100% |

The decomposition explains all three regimes:

- **nominal:** no action shift, because the misfit does not depend on the action.
- **gain:** the measured $\hat L$ equals the true Lipschitz constant of the actuator mismatch, and the action shift grows with intervention size.
- **field:** the reversal comes from the *effective* $L$ at intervened states falling as shields push interventions away from obstacles. It does not come from the selection term.

The bound in Theorem 1(a) is valid in every cell, but loose: about 0.9 vs 0.8 in `gain`.

## What the theory does not give

- A guarantee for *rejected* coverage without Assumption A or without on-support executed actions.
- Recursive feasibility, or multi-step validity of the bound.
