"""SIFT: support-aware uncertainty for shielded RL (online version of the E1 support-aware bound).

Prediction of the next position for action a in state s:
    p + dt a + d_hat + f_hat(s, a)
  d_hat    the contracting drift observer (as in the `adaptive` filter)
  f_hat    a small MLP fitted online to e - d_hat on *executed* transitions only
Uncertainty margin:
    m(s, a) = q * (1 + beta * d(s, a))
  d(s, a)  mean distance to the k nearest (standardised) training inputs of f_hat
  beta     selected on a held-out executed tuning split
  q        split-conformal quantile on a separate held-out executed calibration split

This is a data-driven bound: its coverage is marginal and holds for exchangeable *executed*
data only.  No worst-case guarantee is claimed (see docs/safety.md).
"""
import numpy as np
import torch
import torch.nn as nn

from safenav.filters import CBFSafetyFilter, ContractionMargin, solve_qp_2d

BETAS = [0.0, 0.25, 0.5, 1, 2, 4, 8, 16]


def features(p, a, centers, radii):
    """Action, position, and the nearest obstacle's relative position and clearance."""
    clearance = np.linalg.norm(centers - p, axis=1) - radii
    j = int(np.argmin(clearance))
    return np.concatenate([a, p, centers[j] - p, [clearance[j]]])


def conformal_q(scores, alpha):
    n = len(scores)
    return float(np.quantile(scores, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n), method="higher"))


class ResidualModel:
    def __init__(self, alpha=0.1, k=10, min_obs=1500, refit_every=2000, max_obs=20_000, support=True,
                 iters=600, seed=0):
        self.alpha, self.k, self.min_obs, self.refit_every, self.max_obs = alpha, k, min_obs, refit_every, max_obs
        self.support, self.iters, self.seed = support, iters, seed
        self.X, self.R, self.E = [], [], []
        self.ready, self.frozen, self.since_fit, self.n_fits = False, False, 0, 0
        self.beta, self.q = 0.0, np.inf

    def add(self, x, r, episode):
        if self.frozen:
            return
        self.X.append(x)
        self.R.append(r)
        self.E.append(episode)
        if len(self.X) > self.max_obs:
            del self.X[0], self.R[0], self.E[0]
        self.since_fit += 1
        if len(self.X) >= self.min_obs and (not self.ready or self.since_fit >= self.refit_every):
            self.refit()

    def _mlp(self, z):
        h = np.maximum(z @ self.W[0] + self.b[0], 0)
        h = np.maximum(h @ self.W[1] + self.b[1], 0)
        return h @ self.W[2] + self.b[2]

    def _knn(self, z, chunk=256):
        k = min(self.k, len(self.Zfit))
        sq_ref = (self.Zfit ** 2).sum(1)
        out = []
        for i in range(0, len(z), chunk):
            zc = z[i:i + chunk]
            d2 = (zc ** 2).sum(1)[:, None] + sq_ref[None] - 2 * zc @ self.Zfit.T
            d = np.sqrt(np.maximum(d2, 0))
            out.append(np.partition(d, k - 1, axis=1)[:, :k].mean(1))
        return np.concatenate(out)

    def refit(self):
        X, R, E = np.asarray(self.X), np.asarray(self.R), np.asarray(self.E)
        rng = np.random.default_rng(self.seed + self.n_fits)
        eps = rng.permutation(np.unique(E))
        if len(eps) < 3:
            return
        n_hold = min(len(eps) - 1, max(2, int(np.ceil(0.3 * len(eps)))))
        n_tune = max(1, n_hold // 2)
        is_tune = np.isin(E, eps[:n_tune])
        is_cal = np.isin(E, eps[n_tune:n_hold])
        is_fit = ~(is_tune | is_cal)
        if not (is_fit.any() and is_tune.any() and is_cal.any()):
            return
        self.mu, self.sd = X[is_fit].mean(0), X[is_fit].std(0) + 1e-6
        Z = (X - self.mu) / self.sd
        torch.manual_seed(self.seed + self.n_fits)
        net = nn.Sequential(nn.Linear(Z.shape[1], 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 2))
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
        Zt, Rt = torch.as_tensor(Z[is_fit], dtype=torch.float32), torch.as_tensor(R[is_fit], dtype=torch.float32)
        for _ in range(self.iters):
            idx = torch.randint(0, len(Zt), (256,))
            loss = ((net(Zt[idx]) - Rt[idx]) ** 2).sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        lin = [m for m in net if isinstance(m, nn.Linear)]
        self.W = [m.weight.detach().numpy().T.copy() for m in lin]
        self.b = [m.bias.detach().numpy().copy() for m in lin]
        # kNN reference set: a subsample of the fit inputs keeps the per-step query cheap
        fit_idx = np.flatnonzero(is_fit)
        self.Zfit = Z[rng.choice(fit_idx, min(len(fit_idx), 4000), replace=False)]
        tune_score = np.linalg.norm(R[is_tune] - self._mlp(Z[is_tune]), axis=1)
        tune_dist = self._knn(Z[is_tune])
        self.beta = self._choose_beta(tune_score, tune_dist, rng) if self.support else 0.0
        score = np.linalg.norm(R[is_cal] - self._mlp(Z[is_cal]), axis=1)
        dist = self._knn(Z[is_cal])
        self.q = conformal_q(score / (1 + self.beta * dist), self.alpha)
        self.cal_norm_scores = np.sort(score / (1 + self.beta * dist))  # untouched final calibration episodes
        self.ready, self.since_fit = True, 0
        self.n_fits += 1

    def _choose_beta(self, score, dist, rng):
        edges = np.quantile(dist, [0.5, 0.9])
        idx = rng.permutation(len(score))
        A, B = idx[: len(idx) // 2], idx[len(idx) // 2:]
        best = None
        for beta in BETAS:
            q = conformal_q(score[A] / (1 + beta * dist[A]), self.alpha)
            width = q * (1 + beta * dist[B])
            cov = score[B] <= width
            bins = np.digitize(dist[B], edges)
            eligible = [cov[bins == b].mean() for b in np.unique(bins) if (bins == b).sum() >= 20]
            worst = min(eligible) if eligible else cov.mean()
            key = (round(worst, 3), -width.mean())
            if best is None or key > best[0]:
                best = (key, beta)
        return best[1]

    def predict(self, x):
        z = ((np.asarray(x) - self.mu) / self.sd)[None]
        return self._mlp(z)[0], float(self.q * (1 + self.beta * self._knn(z)[0]))


class SIFTFilter(CBFSafetyFilter):
    """Barrier filter whose offset and margin depend on the action through the support-aware
    residual model.  Before the model is ready it behaves exactly like the contraction filter."""

    def __init__(self, dt, a_max, d_max, delta_max, xi_bar, kappa=0.5, gamma=0.5, arena=None, support=True,
                 max_iters=3, seed=0):
        super().__init__(dt, a_max, ContractionMargin(d_max, delta_max, xi_bar, kappa=kappa), gamma=gamma, arena=arena)
        self.residual_model = ResidualModel(support=support, seed=seed)
        self.max_iters, self.episode, self._last = max_iters, 0, None

    def reset(self):
        super().reset()
        self.episode += 1

    def _feat(self, p, a, centers, radii):
        """Residual-model inputs; subclasses for other plants append state (e.g. velocity)."""
        return features(p, a, centers, radii)

    def _constraints_at(self, p, a, centers, radii):
        """Constraints with the offset/margin the residual model predicts for action a."""
        f_hat, width = self.residual_model.predict(self._feat(p, a, centers, radii))
        mm = self.margin_model
        saved = mm._d_hat
        mm._d_hat = saved + f_hat
        try:
            G, b, _ = self.constraints(p, centers, radii)
        finally:
            mm._d_hat = saved
        # replace the contraction margin by the support-aware one
        m_contr = mm.margin()
        n_barrier = len(b) - 4
        b = b.copy()
        b[:n_barrier] += m_contr - width
        return G, b, width, f_hat

    def __call__(self, p, a_rl, centers, radii):
        import time
        if not self.residual_model.ready:
            a, info = super().__call__(p, a_rl, centers, radii)
            self._last = (p.copy(), a.copy(), centers, radii, self.margin_model.d_hat.copy())
            info.update(sift_active=False, self_consistent=True, d_hat_used=self.margin_model.d_hat.copy())
            return a, info
        t0 = time.perf_counter()
        a, feasible, consistent = a_rl.copy(), True, False
        for _ in range(self.max_iters):
            G, b, width, f_hat = self._constraints_at(p, a, centers, radii)
            if np.all(G @ a <= b + 1e-9):  # the action satisfies its own prediction and margin
                consistent = True
                break
            a, feasible = solve_qp_2d(a_rl, G, b)
            a = np.clip(a, -self.a_max, self.a_max)
        if not consistent:
            G, b, width, f_hat = self._constraints_at(p, a, centers, radii)
            consistent = bool(np.all(G @ a <= b + 1e-9))
        d_used = self.margin_model.d_hat + f_hat
        self._last = (p.copy(), a.copy(), centers, radii, d_used)
        return a, {"feasible": feasible, "margin": width, "time": time.perf_counter() - t0,
                   "backup_used": False, "backup_certified": False, "sift_active": True,
                   "self_consistent": consistent, "d_hat_used": d_used}

    def observe(self, e):
        p, a, centers, radii, _ = self._last
        # learn the part of the error the drift observer does not explain (executed actions only)
        self.residual_model.add(self._feat(p, a, centers, radii), np.asarray(e) - self.margin_model.d_hat, self.episode)
        super().observe(e)


class ACIResidualModel(ResidualModel):
    """SIFT residual model with adaptive conformal inference (Gibbs & Candes, 2021) on top.

    The quantile level is adapted online from the filter's own coverage errors,
        alpha_{t+1} = alpha_t + eta (alpha - err_t),     err_t = 1[residual_t > width_t],
    and the width uses the (1 - alpha_t) quantile of the stored (support-normalised) calibration
    scores.  For alpha_t <= 0 the conformal set is unbounded; the filter then falls back to a
    conservative margin and its checked backup, and the step counts as covered.  Gibbs & Candes'
    deterministic bound then holds for *any* sequence of residuals (misspecified, shifting, or
    adversarial):  |(1/T) sum_t err_t - alpha| <= (max(alpha_1, 1 - alpha_1) + eta) / (eta T).
    This replaces ARCS's scalar-margin inflation by a calibration guarantee on the learned predictor.
    """

    def __init__(self, eta=0.01, fallback_factor=2.0, **kw):
        super().__init__(**kw)
        self.eta, self.fallback_factor = eta, fallback_factor
        self.alpha_t, self.n_err, self.n_obs_cov = self.alpha, 0, 0
        self.cal_scores = None

    def refit(self):
        super().refit()
        if self.ready:
            self.cal_scores = self.cal_norm_scores

    @property
    def in_fallback(self):
        return self.ready and self.alpha_t <= 0

    def predict(self, x):
        z = ((np.asarray(x) - self.mu) / self.sd)[None]
        scale = 1 + self.beta * self._knn(z)[0]
        if self.alpha_t <= 0:
            q = self.fallback_factor * self.cal_scores[-1]
        elif self.alpha_t >= 1:
            q = 0.0
        else:
            q = float(np.quantile(self.cal_scores, 1 - self.alpha_t, method="higher"))
        return self._mlp(z)[0], float(q * scale)

    def update_coverage(self, missed):
        """ACI step; a fallback step (alpha_t <= 0, unbounded conformal set) counts as covered."""
        err = 0.0 if self.alpha_t <= 0 else float(missed)
        self.alpha_t += self.eta * (self.alpha - err)
        self.n_err += err
        self.n_obs_cov += 1


class SIFTACIFilter(SIFTFilter):
    """ARCS + SIFT: SIFT's learned predictor, calibrated online by adaptive conformal inference, with
    a conservative fallback and the checked max-min backup controller when the QP is infeasible."""

    def __init__(self, *args, eta=0.01, seed=0, **kw):
        super().__init__(*args, seed=seed, **kw)
        self.residual_model = ACIResidualModel(eta=eta, support=kw.get("support", True), seed=seed)
        self.backup = True
        self._width_used = None

    def __call__(self, p, a_rl, centers, radii):
        a, info = super().__call__(p, a_rl, centers, radii)
        if not info["feasible"] and not info.get("backup_used"):
            a, certified = self.backup_action(p, centers, radii)
            info.update(backup_used=True, backup_certified=certified)
        self._width_used = info["margin"] if info.get("sift_active") else None
        info["aci_alpha"] = self.residual_model.alpha_t
        info["aci_fallback"] = self.residual_model.in_fallback
        return a, info

    def observe(self, e):
        _, _, _, _, d_used = self._last
        if self._width_used is not None:
            self.residual_model.update_coverage(np.linalg.norm(np.asarray(e) - d_used) > self._width_used)
        super().observe(e)


class EnsembleResidualModel(ResidualModel):
    """Baseline: deep-ensemble epistemic uncertainty (bootstrap ensemble of residual MLPs), conformalised
    for a fair comparison: score = ||e - mean|| / (std + s0), width = q (std + s0), with std the norm of
    the members' per-dimension standard deviation and s0 the median calibration std.  Ensemble
    disagreement also grows away from the data, so this is the natural competitor to the support term."""

    def __init__(self, n_members=5, **kw):
        kw["support"] = False
        super().__init__(**kw)
        self.n_members = n_members

    def _fit_one(self, Zt, Rt, seed):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(Zt.shape[1], 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 2))
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
        for _ in range(self.iters):
            idx = torch.randint(0, len(Zt), (256,))
            loss = ((net(Zt[idx]) - Rt[idx]) ** 2).sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        lin = [m for m in net if isinstance(m, nn.Linear)]
        return [m.weight.detach().numpy().T.copy() for m in lin], [m.bias.detach().numpy().copy() for m in lin]

    def _members(self, z):
        outs = []
        for W, b in self.members:
            h = np.maximum(z @ W[0] + b[0], 0)
            h = np.maximum(h @ W[1] + b[1], 0)
            outs.append(h @ W[2] + b[2])
        outs = np.stack(outs)  # (K, n, 2)
        return outs.mean(0), np.linalg.norm(outs.std(0), axis=-1)

    def refit(self):
        X, R, E = np.asarray(self.X), np.asarray(self.R), np.asarray(self.E)
        rng = np.random.default_rng(self.seed + self.n_fits)
        eps = rng.permutation(np.unique(E))
        is_cal = np.isin(E, eps[: max(1, int(0.3 * len(eps)))])
        if is_cal.all() or not is_cal.any():
            return
        self.mu, self.sd = X[~is_cal].mean(0), X[~is_cal].std(0) + 1e-6
        Z = (X - self.mu) / self.sd
        fit = np.flatnonzero(~is_cal)
        self.members = []
        for k in range(self.n_members):
            boot = rng.choice(fit, len(fit), replace=True)
            self.members.append(self._fit_one(torch.as_tensor(Z[boot], dtype=torch.float32),
                                              torch.as_tensor(R[boot], dtype=torch.float32),
                                              self.seed + 100 * self.n_fits + k))
        mean, std = self._members(Z[is_cal])
        self.s0 = float(np.median(std)) + 1e-9
        score = np.linalg.norm(R[is_cal] - mean, axis=1) / (std + self.s0)
        self.q = conformal_q(score, self.alpha)
        self.ready, self.since_fit = True, 0
        self.n_fits += 1

    def predict(self, x):
        z = ((np.asarray(x) - self.mu) / self.sd)[None]
        mean, std = self._members(z)
        return mean[0], float(self.q * (std[0] + self.s0))


class EnsembleShieldFilter(SIFTFilter):
    """Uncertainty-aware shield baseline: SIFT's filter with the deep-ensemble residual model."""

    def __init__(self, *args, seed=0, **kw):
        super().__init__(*args, seed=seed, **kw)
        self.residual_model = EnsembleResidualModel(seed=seed)
