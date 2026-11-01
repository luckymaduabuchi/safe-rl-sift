"""One-step safety filters (Section 3 of the preproposal).

Every filter solves the same projection problem

    a_safe = argmin_a ||a - a_rl||^2
             s.t.  h_j(p') + dt * n_j(p')^T a >= (1 - gamma) h_j(p) + m_t      for every obstacle j
                   |a_i| <= a_max

where p' = p + d_hat is the nominal position shifted by the estimated drift, n_j = grad h_j(p'),
and m_t is the uncertainty margin.  Because h_j(p) = ||p - c_j|| - r_j is convex in p, the
linearisation is a lower bound: h_j(p' + dt a) >= h_j(p') + dt n_j^T a.  Since h_j is
1-Lipschitz, if the true next position is p' + dt a + e with ||e|| <= m_t, then

    h_j(p_{t+1}) >= (1 - gamma) h_j(p_t),

so h_j >= 0 is forward invariant whenever the QP is feasible and the margin is valid.

The filters differ only in how (d_hat, m_t) are produced -- see the *Margin classes below.
"""
import time

import numpy as np


def solve_qp_2d(a0, G, b, tol=1e-9):
    """Exactly solve min ||a - a0||^2 s.t. G a <= b for a in R^2.

    The optimum is a0 itself, a projection onto one constraint line, or the intersection of two
    lines, so we enumerate all candidates and keep the closest feasible one.
    Returns (a, feasible).  When infeasible, returns the candidate with the smallest worst-case
    violation (a best-effort fallback that callers should log as a solver failure).
    """
    a0 = np.asarray(a0, dtype=np.float64)
    norms2 = np.einsum("ij,ij->i", G, G)
    keep = norms2 > 1e-14
    G, b, norms2 = G[keep], b[keep], norms2[keep]

    cands = [a0[None, :]]
    cands.append(a0[None, :] - ((G @ a0 - b) / norms2)[:, None] * G)
    n = len(b)
    if n >= 2:
        i, j = np.triu_indices(n, k=1)
        det = G[i, 0] * G[j, 1] - G[i, 1] * G[j, 0]
        ok = np.abs(det) > 1e-12
        i, j, det = i[ok], j[ok], det[ok]
        x = (b[i] * G[j, 1] - G[i, 1] * b[j]) / det
        y = (G[i, 0] * b[j] - b[i] * G[j, 0]) / det
        cands.append(np.stack([x, y], axis=1))
    cands = np.concatenate(cands, axis=0)

    viol = (cands @ G.T - b).max(axis=1) if n else np.zeros(len(cands))
    dist = np.sum((cands - a0) ** 2, axis=1)
    feas = viol <= tol * (1 + np.abs(b).max(initial=0.0))
    if feas.any():
        idx = np.flatnonzero(feas)[np.argmin(dist[feas])]
        return cands[idx], True
    return cands[np.argmin(viol)], False


# ---------------------------------------------------------------------------- margins
class FixedMargin:
    """Conventional robust filter: no drift estimate, worst-case margin w_bar = d_max + xi_bar."""

    name = "fixed"

    def __init__(self, margin):
        self.margin_value = float(margin)

    def reset(self):
        pass

    @property
    def d_hat(self):
        return np.zeros(2)

    def margin(self):
        return self.margin_value

    def update(self, e):
        pass

    def skip(self):
        pass


class ContractionMargin:
    """Adaptive, contraction-informed margin.

    Drift observer:   d_hat_{t+1} = Proj_{||.||<=d_max}( d_hat_t + kappa (e_t - d_hat_t) )
    with e_t = p_{t+1} - p_t - dt a_t = d_t + xi_t.  The estimation error eps_t = d_t - d_hat_t obeys

        ||eps_{t+1}|| <= lam ||eps_t|| + delta_max + kappa xi_bar,     lam = 1 - kappa < 1,

    (projection onto a convex set containing d_t is non-expansive), i.e. the error dynamics are
    contracting.  Propagating this bound gives a tube radius

        B_{t+1} = lam B_t + delta_max + kappa xi_bar,   B_0 = d_max,

    which shrinks geometrically to B_inf = (delta_max + kappa xi_bar) / kappa.  The margin needed
    for the next step is m_t = B_t + xi_bar, which is never larger than the fixed margin
    d_max + xi_bar once B_t < d_max.
    """

    name = "contraction"

    def __init__(self, d_max, delta_max, xi_bar, kappa=0.2):
        assert 0 < kappa <= 1
        self.d_max, self.delta_max, self.xi_bar, self.kappa = d_max, delta_max, xi_bar, kappa
        self.lam = 1.0 - kappa
        self.reset()

    def reset(self):
        self._d_hat = np.zeros(2)
        self.B = self.d_max

    @property
    def d_hat(self):
        return self._d_hat

    def margin(self):
        return self.B + self.xi_bar

    def update(self, e):
        d = self._d_hat + self.kappa * (np.asarray(e) - self._d_hat)
        nrm = np.linalg.norm(d)
        if nrm > self.d_max > 0:
            d *= self.d_max / nrm
        self._d_hat = d
        self.B = min(self.lam * self.B + self.delta_max + self.kappa * self.xi_bar, 2 * self.d_max)

    def skip(self):
        # no measurement: d_hat is held, so eps_{t+1} = eps_t + (d_{t+1} - d_t)
        self.B = min(self.B + self.delta_max, 2 * self.d_max)


class ObserverWorstCaseMargin(ContractionMargin):
    """Ablation: the same drift observer, but without the contraction argument.  The only bound on
    the estimation error that then holds is ||d - d_hat|| <= ||d|| + ||d_hat|| <= 2 d_max
    (d_hat is projected onto the d_max ball), so the guaranteed margin is 2 d_max + xi_bar."""

    name = "observer_worst_case"

    def margin(self):
        return 2 * self.d_max + self.xi_bar


class ARCSMargin:
    """ARCS: Adaptive Risk-Calibrated Contraction Shielding.

    Certified mode is the contraction filter (observer d_hat, tube B_t, margin B_t + xi_bar).  After
    every step it runs a certificate check on the observed error e_t:

        ||e_t - d_hat_t|| <= B_t + xi_bar    and    ||e_t|| <= d_max + xi_bar.

    Both inequalities hold for every disturbance satisfying the assumptions, so an alarm proves the
    assumptions are violated (no false alarms).  The first one is also exactly the condition the
    one-step safety proof needs, so every step on which the certificate actually failed raises an
    alarm (see docs/safety.md).

    On an alarm, ARCS (i) recalibrates: it inflates the assumed bounds by `inflate` until they cover
    the observed error, and restarts the tube at its worst case 2 d_max; and (ii) if `fallback`,
    switches for `fallback_steps` steps to a conservative mode: no drift compensation, and margin
    max(d_max + xi_bar, inflate * max recent ||e||) at the recalibrated bounds.  The recalibrated
    bounds are data-driven, so the guarantee after recalibration is conditional on them being valid.

    `contraction=False` replaces the tube by the bound that holds without the contraction argument,
    ||d - d_hat|| <= 2 d_max.  The scale persists across episodes (it describes the plant).

    `decay` (ARCS v2, method `arcs2`): v1 recalibration only ever inflates, so one burst of large
    errors (e.g. random exploration under actuator mismatch) fixes an over-conservative margin for
    the rest of training (main study, gain environment).  With `decay`, after `hold` alarm-free
    steps the scale shrinks geometrically (factor `decay` per step) back toward 1; if it shrinks too
    far the sound monitor fires again and re-inflates it, so the assumed bounds track the errors
    actually being observed.  `certificate_only` (also v2): recalibrate only when the certificate
    itself fails (M1).  A violation of the raw-error bound (M2) alone is logged as `last_warning` but
    does not inflate the bounds: under actuator mismatch the observer absorbs most of the persistent
    error, so M2 fires constantly while the certificate holds.  Both monitor properties are kept:
    an M1 alarm still proves an assumption is violated, and M1 is exactly the certificate.
    """

    def __init__(self, d_max, delta_max, xi_bar, kappa=0.5, contraction=True, fallback=True,
                 inflate=1.5, fallback_steps=20, window=20, tol=1e-9, decay=None, hold=200,
                 certificate_only=False):
        assert 0 < kappa <= 1
        self.base = np.array([d_max, delta_max, xi_bar], dtype=float)
        self.kappa, self.lam = kappa, 1.0 - kappa
        self.contraction, self.fallback = contraction, fallback
        self.inflate, self.fallback_steps, self.window, self.tol = inflate, fallback_steps, window, tol
        self.name = "arcs" + ("" if contraction else "_nocontraction") + ("" if fallback else "_nofallback")
        self.decay, self.hold, self.certificate_only = decay, hold, certificate_only
        self.last_warning = False
        self.scale, self.n_alarms, self.since_alarm = 1.0, 0, 0
        self.reset()

    @property
    def bounds(self):
        return self.base * self.scale  # (d_max, delta_max, xi_bar)

    def reset(self):
        self._d_hat = np.zeros(2)
        self.B = self.bounds[0]
        self.fb_left, self.recent, self.last_alarm = 0, [], False

    @property
    def in_fallback(self):
        return self.fb_left > 0

    @property
    def d_hat(self):
        return np.zeros(2) if self.in_fallback else self._d_hat

    def tube(self):
        return self.B if self.contraction else 2 * self.bounds[0]

    def margin(self):
        d_max, _, xi_bar = self.bounds
        if self.in_fallback:
            emp = self.inflate * max(self.recent[-self.window:]) if self.recent else 0.0
            return max(d_max + xi_bar, emp)
        return self.tube() + xi_bar

    def update(self, e):
        e = np.asarray(e, dtype=float)
        d_max, delta_max, xi_bar = self.bounds
        e_norm = float(np.linalg.norm(e))
        self.recent.append(e_norm)
        cert_violated = np.linalg.norm(e - self._d_hat) > self.tube() + xi_bar + self.tol  # (M1)
        bound_violated = e_norm > d_max + xi_bar + self.tol  # (M2)
        alarm = cert_violated or (bound_violated and not self.certificate_only)
        self.last_alarm, self.last_warning = bool(alarm), bool(bound_violated)
        if self.fb_left > 0:
            self.fb_left -= 1
        if alarm:
            self.n_alarms += 1
            # recalibrate: inflate the assumed bounds until they cover the observed error
            self.scale = max(self.scale * self.inflate,
                             self.inflate * e_norm / (self.base[0] + self.base[2]))
            d_max, delta_max, xi_bar = self.bounds
            self.B = 2 * d_max
            if self.fallback:
                self.fb_left = self.fallback_steps
        d = self._d_hat + self.kappa * (e - self._d_hat)
        nrm = np.linalg.norm(d)
        if nrm > d_max > 0:
            d *= d_max / nrm
        self._d_hat = d
        if not alarm:
            self.B = min(self.lam * self.B + delta_max + self.kappa * xi_bar, 2 * d_max)
        self.since_alarm = 0 if alarm else self.since_alarm + 1
        if self.decay is not None and self.since_alarm > self.hold and self.scale > 1.0:
            self.scale = max(1.0, self.scale * self.decay)
            d_max_new, _, _ = self.bounds
            self.B = min(self.B, 2 * d_max_new)  # keep the tube inside its (shrunk) worst case

    def skip(self):
        self.B = min(self.B + self.bounds[1], 2 * self.bounds[0])
        if self.fb_left > 0:
            self.fb_left -= 1


class EmpiricalMargin:
    """Ablation: data-driven margin without the contraction bound.

    margin = inflate * max_{last `window` steps} ||residual||, where the residual is e_t - d_hat_t
    if `compensate` (drift observer as above) else e_t.  Until `min_samples` residuals have been
    seen, `init_margin` is used.  This carries no formal guarantee.
    """

    def __init__(self, init_margin, window=20, inflate=1.2, compensate=True, kappa=0.2,
                 d_max=np.inf, min_samples=5):
        self.init_margin, self.window, self.inflate = init_margin, window, inflate
        self.compensate, self.kappa, self.d_max, self.min_samples = compensate, kappa, d_max, min_samples
        self.name = "empirical_comp" if compensate else "empirical"
        self.reset()

    def reset(self):
        self._d_hat = np.zeros(2)
        self.residuals = []

    @property
    def d_hat(self):
        return self._d_hat if self.compensate else np.zeros(2)

    def margin(self):
        if len(self.residuals) < self.min_samples:
            return self.init_margin
        return self.inflate * max(self.residuals[-self.window:])

    def update(self, e):
        e = np.asarray(e)
        self.residuals.append(float(np.linalg.norm(e - self.d_hat)))
        if self.compensate:
            d = self._d_hat + self.kappa * (e - self._d_hat)
            nrm = np.linalg.norm(d)
            if nrm > self.d_max:
                d *= self.d_max / nrm
            self._d_hat = d

    def skip(self):
        pass


# ---------------------------------------------------------------------------- filter
class CBFSafetyFilter:
    """Obstacles h_j and, if `arena` is given, the walls h_w(p) = arena - s p_i (s = +-1) are
    enforced with the same robust discrete-time barrier condition.  The walls are not part of the
    task cost, but keeping the robot off them avoids the unmodelled position clipping that would
    otherwise break the margin argument."""

    def __init__(self, dt, a_max, margin_model, gamma=0.5, arena=None, backup=False):
        self.dt, self.a_max, self.gamma, self.arena = dt, a_max, gamma, arena
        self.margin_model = margin_model
        self.backup = backup

    def reset(self):
        self.margin_model.reset()

    def constraints(self, p, centers, radii, gamma=None):
        """Barrier rows (obstacles, then walls) followed by the 4 action-box rows."""
        gamma = self.gamma if gamma is None else gamma
        d_hat = self.margin_model.d_hat
        m = self.margin_model.margin()
        p_nom = p + d_hat
        diff = p_nom - centers
        dist = np.linalg.norm(diff, axis=1)
        n = diff / np.maximum(dist, 1e-9)[:, None]
        h_nom = dist - radii
        h_now = np.linalg.norm(p - centers, axis=1) - radii
        # -dt n^T a <= h(p') - (1-gamma) h(p) - m
        G_obs = -self.dt * n
        b_obs = h_nom - (1 - gamma) * h_now - m - 1e-6  # tiny slack absorbs QP tolerance
        E = np.array([[1.0, 0], [-1.0, 0], [0, 1.0], [0, -1.0]])
        Gs, bs = [G_obs], [b_obs]
        if self.arena is not None:
            # h_w(p) = arena - E p ;  dt E a <= h_w(p') - (1-gamma) h_w(p) - m
            Gs.append(self.dt * E)
            bs.append((self.arena - E @ p_nom) - (1 - gamma) * (self.arena - E @ p) - m)
        Gs.append(E)
        bs.append(np.full(4, self.a_max))
        return np.vstack(Gs), np.concatenate(bs), m

    def backup_action(self, p, centers, radii):
        """Backup controller: the action maximising the smallest robust one-step safety slack,

            max_a min_k [ h_k(p') + dt grad h_k(p')^T a - m ]    s.t. |a_i| <= a_max,

        an LP in (a, s).  Its safety condition is checked, not assumed: if the optimal slack s* >= 0
        the backup action certifies h_k(p_{t+1}) >= 0 for every k under the current margin (Prop. 1
        with gamma = 1).  If s* < 0 no action can certify the next step; the maximin action is still
        the least-unsafe choice and the failure is reported."""
        from scipy.optimize import linprog
        G, b, _ = self.constraints(p, centers, radii, gamma=1.0)
        Gk, bk = G[:-4], b[:-4]  # barrier rows; the box is enforced through the variable bounds
        res = linprog(c=[0.0, 0.0, -1.0], A_ub=np.hstack([Gk, np.ones((len(bk), 1))]), b_ub=bk,
                      bounds=[(-self.a_max, self.a_max)] * 2 + [(None, None)], method="highs")
        if not res.success:
            return np.zeros(2), False
        return np.clip(res.x[:2], -self.a_max, self.a_max), bool(res.x[2] >= 0)

    def __call__(self, p, a_rl, centers, radii):
        t0 = time.perf_counter()
        G, b, m = self.constraints(p, centers, radii)
        a, feasible = solve_qp_2d(a_rl, G, b)
        backup_used = backup_certified = False
        if self.backup and not feasible:
            a, backup_certified = self.backup_action(p, centers, radii)
            backup_used = True
        a = np.clip(a, -self.a_max, self.a_max)
        return a, {"feasible": feasible, "margin": m, "time": time.perf_counter() - t0,
                   "backup_used": backup_used, "backup_certified": backup_certified}

    def observe(self, e):
        self.margin_model.update(e)

    def skip(self):
        self.margin_model.skip()


class RecoveryFilter(CBFSafetyFilter):
    """Recovery-aware variant (E4): accept an action only if, from its predicted next position, the
    checked backup still has non-negative slack, i.e. a certified action will exist at the next step.
    Otherwise search a grid over the action box for the action closest to the proposal that satisfies
    both the one-step constraints and this two-step recoverability check; if none does, use the backup.
    The lookahead uses the nominal next position, so it is a heuristic, not a guarantee."""

    def __init__(self, *args, grid=9, **kw):
        super().__init__(*args, backup=True, **kw)
        g = np.linspace(-self.a_max, self.a_max, grid)
        self.candidates = np.array([[x, y] for x in g for y in g])

    def _max_slack(self, q, centers, radii):
        from scipy.optimize import linprog
        G, b, _ = self.constraints(q, centers, radii, gamma=1.0)
        Gk, bk = G[:-4], b[:-4]
        res = linprog(c=[0.0, 0.0, -1.0], A_ub=np.hstack([Gk, np.ones((len(bk), 1))]), b_ub=bk,
                      bounds=[(-self.a_max, self.a_max)] * 2 + [(None, None)], method="highs")
        return res.x[2] if res.success else -np.inf

    def recoverable(self, p, a, centers, radii):
        p_next = p + self.dt * a + self.margin_model.d_hat
        return self._max_slack(p_next, centers, radii) >= 0

    def __call__(self, p, a_rl, centers, radii):
        a, info = super().__call__(p, a_rl, centers, radii)
        info["rec_rejected"] = False
        if self.recoverable(p, a, centers, radii):
            return a, info
        info["rec_rejected"] = True
        G, b, _ = self.constraints(p, centers, radii)
        ok = np.all(self.candidates @ G.T <= b + 1e-9, axis=1)
        for i in np.argsort(np.linalg.norm(self.candidates - a_rl, axis=1)):
            if ok[i] and self.recoverable(p, self.candidates[i], centers, radii):
                return self.candidates[i].copy(), info
        a_b, certified = self.backup_action(p, centers, radii)
        info.update(backup_used=True, backup_certified=certified)
        return a_b, info


def make_filter(method, env_cfg, gamma=0.5, kappa=0.5, assumed_scale=1.0):
    """Build the filter for a method name.  `assumed_scale` scales the disturbance bounds the
    filter *believes* (to study misspecification); the environment's true bounds are untouched."""
    d_max = env_cfg.d_max * assumed_scale
    xi_bar = env_cfg.xi_bar * assumed_scale
    delta_max = env_cfg.delta_max * assumed_scale
    w_bar = d_max + xi_bar
    if method in ("sac", "sac_lag"):
        return None
    if method == "adaptive_rec":
        return RecoveryFilter(env_cfg.dt, env_cfg.a_max, ContractionMargin(d_max, delta_max, xi_bar, kappa=kappa),
                              gamma=gamma, arena=env_cfg.arena)
    if method == "ens_shield":
        from safenav.sift import EnsembleShieldFilter
        return EnsembleShieldFilter(env_cfg.dt, env_cfg.a_max, d_max, delta_max, xi_bar, kappa=kappa, gamma=gamma,
                                    arena=env_cfg.arena)
    if method == "arcs_sift":
        from safenav.sift import SIFTACIFilter
        return SIFTACIFilter(env_cfg.dt, env_cfg.a_max, d_max, delta_max, xi_bar, kappa=kappa, gamma=gamma,
                             arena=env_cfg.arena, support=True)
    if method in ("sift", "sift_nosupport"):
        from safenav.sift import SIFTFilter
        return SIFTFilter(env_cfg.dt, env_cfg.a_max, d_max, delta_max, xi_bar, kappa=kappa, gamma=gamma,
                          arena=env_cfg.arena, support=method == "sift")
    if method == "fixed":
        mm = FixedMargin(w_bar)
    elif method == "adaptive":
        mm = ContractionMargin(d_max, delta_max, xi_bar, kappa=kappa)
    elif method == "adaptive_nocontraction":
        mm = ObserverWorstCaseMargin(d_max, delta_max, xi_bar, kappa=kappa)
    elif method == "arcs":
        mm = ARCSMargin(d_max, delta_max, xi_bar, kappa=kappa)
    elif method == "arcs2":
        mm = ARCSMargin(d_max, delta_max, xi_bar, kappa=kappa, decay=0.98, hold=50, certificate_only=True)
    elif method == "arcs_nocontraction":
        mm = ARCSMargin(d_max, delta_max, xi_bar, kappa=kappa, contraction=False)
    elif method == "arcs_nofallback":
        mm = ARCSMargin(d_max, delta_max, xi_bar, kappa=kappa, fallback=False)
    elif method == "adaptive_empirical":
        mm = EmpiricalMargin(w_bar, compensate=True, kappa=kappa, d_max=d_max)
    elif method == "empirical":
        mm = EmpiricalMargin(w_bar, compensate=False)
    elif method == "nominal":  # no margin, no estimate: shows why robustness is needed
        mm = FixedMargin(0.0)
    else:
        raise ValueError(f"unknown method {method}")
    # ARCS's certificate-aware fallback includes the checked backup controller; its no-fallback
    # ablation drops both the fallback mode and the backup
    backup = method in ("arcs", "arcs2", "arcs_nocontraction")
    return CBFSafetyFilter(env_cfg.dt, env_cfg.a_max, mm, gamma=gamma, arena=env_cfg.arena, backup=backup)
