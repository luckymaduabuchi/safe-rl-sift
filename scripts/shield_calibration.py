"""E1: does shielding create poorly calibrated dynamics-model uncertainty?  (+ E2 / step 5)

Mechanism under test: a shield only lets the executed action generate data, so a residual model
fitted on shielded experience never sees outcomes of the actions it rejects.  If the model error
depends on (s, a), its uncertainty bound may under-cover exactly the actions the shield rejects.

Design (one factor varied, the others held fixed):
  * policy       fixed: a trained, unfiltered SAC policy, sampled stochastically
  * environment  fixed per variant:
                   nominal  model error = w_t, independent of (s, a)       -> control, predicted null
                   field    pull toward obstacles, evaluated mid-step      -> error depends on (s, a)
                   gain     actuator gain 1.5                              -> error depends on a
  * data size    fixed: the same number of executed transitions per condition
  * varied       shield strength: none, or the fixed-margin filter with margin lam * w_bar

For each condition:
  1. roll out the shielded policy; at every step clone the simulator and execute the *proposed*
     action in the clone (counterfactual; the clone is discarded and never used for training)
  2. fit a residual model f_hat(s, a) on executed transitions only (train split)
  3. split-conformal bound on ||e - f_hat|| from held-out executed transitions (coverage 1 - alpha)
  4. measure coverage on fresh executed transitions and on rejected (counterfactual) actions,
     overall and by support distance d(s, a) = mean distance to the k nearest training pairs
  5. support-aware bound: score ||e - f_hat|| / (1 + beta d), beta chosen on executed data only
     (cross-fitted worst-support-bin coverage), compared with the global bound (beta = 0)
Everything is saved under results/e1/.
"""
import argparse
import copy
import os
import time
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.optimize import minimize

from safenav.env import EnvConfig, PointNavEnv
from safenav.evaluate import load_run
from safenav.filters import CBFSafetyFilter, FixedMargin
from safenav.wrappers import SafetyFilterWrapper

ENVS = {"nominal": {}, "field": {"field_strength": 0.04, "field_range": 0.1},
        "gain": {"shift_step": 0, "shift_kind": "gain", "shift_scale": 1.5}}
SHIELDS = [None, 0.0, 1.0, 2.0, 3.0]  # None = no shield; else margin multiplier on w_bar
ALPHA, K_NN, LOCAL_CAL_K = 0.1, 10, 128
BETAS = [0.0, 0.25, 0.5, 1, 2, 4, 8, 16]


def split_episode_roles(episode, rng):
    """Disjoint fit, beta-tuning, and final-conformal subsets.

    Selecting beta is model selection.  The final conformal quantile must therefore use data that
    neither trained the predictor nor selected beta.  Normal experiments split by episode to avoid
    layout/drift leakage; the row-level fallback is solely for tiny one-episode smoke tests.
    """
    n = len(episode)
    eps = rng.permutation(np.unique(episode))
    if len(eps) >= 3:
        n_hold = min(len(eps) - 1, max(2, int(np.ceil(0.3 * len(eps)))))
        n_tune = max(1, n_hold // 2)
        tune = np.isin(episode, eps[:n_tune])
        cal = np.isin(episode, eps[n_tune:n_hold])
        fit = ~(tune | cal)
    else:
        order = rng.permutation(n)
        n_tune, n_cal = max(1, n // 6), max(1, n // 6)
        tune, cal = np.zeros(n, bool), np.zeros(n, bool)
        tune[order[:n_tune]], cal[order[n_tune:n_tune + n_cal]] = True, True
        fit = ~(tune | cal)
    if not (fit.any() and tune.any() and cal.any()):
        raise ValueError("Need nonempty fit, beta-tuning, and final-calibration subsets")
    return fit, tune, cal


def collect(policy_run, env_name, lam, seed, n_steps):
    torch.set_num_threads(1)
    agent, _, nominal = load_run(policy_run)
    cfg = replace(nominal, **ENVS[env_name])
    w_bar = nominal.d_max + nominal.xi_bar
    filt = None if lam is None else CBFSafetyFilter(cfg.dt, cfg.a_max, FixedMargin(lam * w_bar), arena=cfg.arena)
    env = SafetyFilterWrapper(PointNavEnv(cfg), filt)
    base = env.unwrapped
    torch.manual_seed(seed)
    rec = {k: [] for k in ("obs", "a_rl", "a_exec", "e_exec", "e_cf", "intervened", "cf_cost", "episode")}
    ep = 0
    obs, _ = env.reset(seed=seed * 100_000)
    while len(rec["obs"]) < n_steps:
        a = agent.act(obs, deterministic=False)
        clone = copy.deepcopy(base)  # same state and RNG -> same exogenous noise
        p = base.p.copy()
        obs2, _, term, trunc, info = env.step(a)
        a_rl, a_ex = info["proposed_action"], info["executed_action"].astype(np.float64)
        # counterfactual: the proposed action in the cloned simulator
        _, _, _, _, cf = clone.step(a_rl)
        e_cf = (cf["gain"] - 1.0) * cfg.dt * a_rl + cf["w"]
        e_ex = (info["gain"] - 1.0) * cfg.dt * a_ex + info["w"]
        for k, v in (("obs", obs), ("a_rl", a_rl), ("a_exec", a_ex), ("e_exec", e_ex), ("e_cf", e_cf),
                     ("intervened", info["intervened"]), ("cf_cost", cf["cost"]), ("episode", ep)):
            rec[k].append(v)
        obs = obs2
        if term or trunc:
            ep += 1
            obs, _ = env.reset(seed=seed * 100_000 + ep)
    return {k: np.asarray(v) for k, v in rec.items()}


def local_features(obs, a, robot_radius=EnvConfig().robot_radius):
    """Features the dynamics can depend on: action, position, and the nearest obstacle's relative
    position and clearance.  Deliberately excludes the full obstacle layout, which identifies the
    episode and lets a model memorise per-episode drift."""
    p = obs[:, :2]
    obst = obs[:, 4:].reshape(len(obs), -1, 3)
    clearance = np.linalg.norm(obst[:, :, :2], axis=2) - obst[:, :, 2] - robot_radius
    j = clearance.argmin(1)
    rows = np.arange(len(obs))
    return np.hstack([a, p, obst[rows, j, :2], clearance[rows, j][:, None]])


def causal_drift(e, episode, kappa=0.5):
    """The filter's drift observer, run causally within each episode: d_hat_t uses e_0..e_{t-1}.
    It is shared by the executed and the rejected action of a step (same history)."""
    d_hat = np.zeros_like(e)
    cur = np.zeros(2)
    for t in range(len(e)):
        if t == 0 or episode[t] != episode[t - 1]:
            cur = np.zeros(2)
        d_hat[t] = cur
        cur = cur + kappa * (e[t] - cur)
    return d_hat


def fit_mlp(x, y, iters=1000, seed=0):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(x.shape[1], 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 2))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    X, Y = torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(y, dtype=torch.float32)
    for _ in range(iters):
        idx = torch.randint(0, len(X), (512,))
        loss = ((net(X[idx]) - Y[idx]) ** 2).sum(-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return lambda z: net(torch.as_tensor(z, dtype=torch.float32)).detach().numpy()


def knn_dist(train, query, k=K_NN, chunk=2048):
    T = torch.as_tensor(train, dtype=torch.float32)
    out = []
    for i in range(0, len(query), chunk):
        D = torch.cdist(torch.as_tensor(query[i:i + chunk], dtype=torch.float32), T)
        out.append(D.topk(k, largest=False).values.mean(1).numpy())
    return np.concatenate(out) if out else np.zeros(0)


def conformal_q(scores, alpha=ALPHA):
    n = len(scores)
    return np.quantile(scores, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n), method="higher")


def local_conformal_widths(x_cal, scores_cal, x_query, k=LOCAL_CAL_K, alpha=ALPHA,
                           chunk=1024):
    """Fixed-k nearest-neighbour conformal comparator.

    This is intentionally a *local heuristic*, rather than being presented as a distribution-free
    guarantee.  The neighbourhood size is fixed before collecting outcomes; all residual scores
    remain from the final calibration split.  It answers the important empirical question of
    whether SIFT is simply benefiting from local calibration.
    """
    if len(scores_cal) == 0:
        raise ValueError("Need final-calibration scores")
    kk = min(k, len(scores_cal))
    rank = min(kk, int(np.ceil((kk + 1) * (1 - alpha)))) - 1
    cal = torch.as_tensor(x_cal, dtype=torch.float32)
    out = []
    for start in range(0, len(x_query), chunk):
        d = torch.cdist(torch.as_tensor(x_query[start:start + chunk], dtype=torch.float32), cal)
        idx = d.topk(kk, largest=False).indices.numpy()
        out.append(np.partition(scores_cal[idx], rank, axis=1)[:, rank])
    return np.concatenate(out) if out else np.zeros(0)


def fit_density_ratio(source, target, seed):
    """Fit a bounded linear density-ratio estimate using covariates only.

    The source is executed ``fit`` data and the target is proposed actions at intervened fit
    states.  No calibration or counterfactual outcome is used.  This makes the comparator a
    conventional covariate-shift weighted conformal baseline, conditional on overlap and a
    correct ratio model; neither condition is claimed to hold automatically under shielding.
    """
    if len(source) < 8 or len(target) < 8:
        return lambda x: np.ones(len(x), dtype=float)
    both = np.vstack([source, target])
    mean, scale = both.mean(0), both.std(0) + 1e-6
    x = (both - mean) / scale
    y = np.r_[np.zeros(len(source)), np.ones(len(target))]
    torch.manual_seed(seed + 17_291)
    net = nn.Linear(x.shape[1], 1)
    opt = torch.optim.Adam(net.parameters(), lr=2e-2, weight_decay=1e-4)
    X, Y = torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(y[:, None], dtype=torch.float32)
    for _ in range(400):
        idx = torch.randint(0, len(X), (min(1024, len(X)),))
        loss = nn.functional.binary_cross_entropy_with_logits(net(X[idx]), Y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()

    prior = len(source) / len(target)
    def ratio(query):
        z = torch.as_tensor((query - mean) / scale, dtype=torch.float32)
        prob = torch.sigmoid(net(z)).detach().numpy().reshape(-1)
        # Clipping is pre-specified numerical stabilisation, reported with the results.  It also
        # makes explicit that this is an empirical comparator, not an oracle-weight guarantee.
        return np.clip(prior * prob / np.maximum(1 - prob, 1e-6), 0.02, 50.0)
    return ratio


def fit_kmm_ratio(source, target, seed, max_points=256, bound=10.0, mean_tolerance=0.10):
    """Kernel-mean-matching density-ratio comparator.

    KMM estimates non-negative source weights by solving its constrained kernel
    mean-matching quadratic program, using covariates only.  The program is
    solved on a pre-specified, deterministic-size subsample to keep the
    experiment tractable; a Gaussian-kernel smoother extends its weights to
    held-out calibration and query covariates.  This is consequently a real
    KMM-based weighted-conformal comparator, rather than the logistic
    density-ratio baseline used by ``weighted_shift``.  As with any KMM method,
    it requires support overlap and is empirical here, not a rejected-action
    coverage guarantee.
    """
    source, target = np.asarray(source, float), np.asarray(target, float)
    if len(source) < 8 or len(target) < 8:
        return lambda x: np.ones(len(x), dtype=float)
    rng = np.random.default_rng(seed + 91_771)
    xs = source[rng.choice(len(source), min(max_points, len(source)), replace=False)]
    xt = target[rng.choice(len(target), min(max_points, len(target)), replace=False)]
    # Median-distance bandwidth is fixed using covariates before any residual
    # scores are read.  A positive fallback handles degenerate smoke tests.
    probe = np.vstack([xs, xt])
    pairs = probe[rng.integers(len(probe), size=(min(4096, len(probe) ** 2), 2))]
    dist = np.linalg.norm(pairs[:, 0] - pairs[:, 1], axis=1)
    bandwidth = max(float(np.median(dist[dist > 0])) if np.any(dist > 0) else 0.0, 1e-3)

    def kernel(a, b):
        aa = (a * a).sum(1)[:, None]
        bb = (b * b).sum(1)[None, :]
        return np.exp(-np.maximum(aa + bb - 2 * a @ b.T, 0.0) / (2 * bandwidth ** 2))

    K = kernel(xs, xs) + 1e-7 * np.eye(len(xs))
    kappa = len(xs) / len(xt) * kernel(xs, xt).sum(1)
    objective = lambda w: 0.5 * w @ K @ w - kappa @ w
    gradient = lambda w: K @ w - kappa
    constraints = [
        {"type": "ineq", "fun": lambda w: (1 + mean_tolerance) - w.mean(),
         "jac": lambda w: -np.ones_like(w) / len(w)},
        {"type": "ineq", "fun": lambda w: w.mean() - (1 - mean_tolerance),
         "jac": lambda w: np.ones_like(w) / len(w)},
    ]
    sol = minimize(objective, np.ones(len(xs)), jac=gradient, bounds=[(0.0, bound)] * len(xs),
                   constraints=constraints, method="SLSQP", options={"maxiter": 300, "ftol": 1e-8})
    weights = sol.x if sol.success and np.all(np.isfinite(sol.x)) else np.ones(len(xs))

    def ratio(query):
        q = np.asarray(query, float)
        a = kernel(q, xs)
        # Nadaraya--Watson extension of KMM's source weights.  Normalising on
        # the observed source data preserves mean weight one for the weighted
        # conformal calculation while retaining KMM's bounded-overlap design.
        raw = (a @ weights) / np.maximum(a.sum(1), 1e-12)
        src = kernel(source, xs)
        norm = ((src @ weights) / np.maximum(src.sum(1), 1e-12)).mean()
        return np.clip(raw / max(norm, 1e-12), 0.0, bound)
    return ratio


def weighted_conformal_widths(scores_cal, weights_cal, weights_query, alpha=ALPHA):
    """Weighted split-conformal quantiles with the required point mass at infinity.

    If the test covariate gets too much importance mass, the exact weighted construction returns
    infinity.  Replacing it by the largest observed score would make the comparison look nicer
    but would silently change the method, so infinities are preserved in the output.
    """
    order = np.argsort(scores_cal)
    score, weight = scores_cal[order], np.maximum(weights_cal[order], 0)
    cumulative = np.cumsum(weight)
    out = np.empty(len(weights_query))
    base = cumulative[-1]
    for i, w in enumerate(np.maximum(weights_query, 0)):
        j = np.searchsorted(cumulative, (1 - alpha) * (base + w), side="left")
        out[i] = score[j] if j < len(score) else np.inf
    return out


def choose_beta(score_cal, d_cal, edges, rng, alpha=ALPHA):
    """Cross-fitted on executed calibration data only: maximise the worst support-bin coverage
    (ties -> smaller mean margin)."""
    idx = rng.permutation(len(score_cal))
    A, B = idx[: len(idx) // 2], idx[len(idx) // 2:]
    best = None
    for beta in BETAS:
        q = conformal_q(score_cal[A] / (1 + beta * d_cal[A]), alpha)
        cov_b = score_cal[B] <= q * (1 + beta * d_cal[B])
        bins = np.digitize(d_cal[B], edges)
        eligible = [cov_b[bins == b].mean() for b in np.unique(bins) if (bins == b).sum() >= 20]
        # Tiny smoke/tuning sets need a defined conservative selection rule; normal experiment
        # cells have eligible support bins and use the stated worst-bin objective.
        worst = min(eligible) if eligible else cov_b.mean()
        width = (q * (1 + beta * d_cal[B])).mean()
        key = (round(worst, 3), -width)
        if best is None or key > best[0]:
            best = (key, beta)
    return best[1]


def analyse(train, test, seed, alpha=ALPHA):
    """Fit on executed data of `train`; evaluate on executed and rejected data of `test`."""
    rng = np.random.default_rng(seed)
    # base predictor = the filter's own model (nominal + causal drift observer); the residual
    # model learns only what remains, so per-episode drift is not memorised from features
    train, test = dict(train), dict(test)
    for d in (train, test):
        d_hat = causal_drift(d["e_exec"], d["episode"])
        d["e_exec"], d["e_cf"] = d["e_exec"] - d_hat, d["e_cf"] - d_hat
    x_all = local_features(train["obs"], train["a_exec"])
    # split by episode: the obstacle layout in the observation identifies an episode and the drift
    # is nearly constant within one, so a per-step split leaks and breaks conformal exchangeability
    fit, tune, cal = split_episode_roles(train["episode"], rng)
    tr, tune, cal = np.flatnonzero(fit), np.flatnonzero(tune), np.flatnonzero(cal)
    mu, sd = x_all[tr].mean(0), x_all[tr].std(0) + 1e-6
    z = lambda x: (x - mu) / sd
    rows = []
    x_prop_fit = local_features(train["obs"][tr], train["a_rl"][tr])
    x_prop_fit = x_prop_fit[train["intervened"][tr]]
    for model in ("global", "mlp"):
        if model == "global":
            m = train["e_exec"][tr].mean(0)
            pred = lambda x: np.broadcast_to(m, (len(x), 2))
        else:
            pred = fit_mlp(z(x_all[tr]), train["e_exec"][tr], seed=seed)
        s_tune = np.linalg.norm(train["e_exec"][tune] - pred(z(x_all[tune])), axis=1)
        d_tune = knn_dist(z(x_all[tr]), z(x_all[tune]))
        edges = np.quantile(d_tune, [0.5, 0.9, 0.99])  # fixed before final calibration/test
        beta = choose_beta(s_tune, d_tune, edges, rng, alpha=alpha)
        s_cal = np.linalg.norm(train["e_exec"][cal] - pred(z(x_all[cal])), axis=1)
        d_cal = knn_dist(z(x_all[tr]), z(x_all[cal]))
        ratio = fit_density_ratio(z(x_all[tr]), z(x_prop_fit), seed)
        kmm_ratio = fit_kmm_ratio(z(x_all[cal]), z(x_prop_fit), seed)
        w_cal = ratio(z(x_all[cal]))
        w_cal_kmm = kmm_ratio(z(x_all[cal]))
        sets = {"executed": (local_features(test["obs"], test["a_exec"]), test["e_exec"], np.ones(len(test["obs"]), bool)),
                "rejected": (local_features(test["obs"], test["a_rl"]), test["e_cf"], test["intervened"])}
        for set_name, (x, e, mask) in sets.items():
            if mask.sum() == 0:
                continue
            x, e = x[mask], e[mask]
            zx = z(x)
            d = knn_dist(z(x_all[tr]), zx)
            err = np.linalg.norm(e - pred(zx), axis=1)
            q_global = conformal_q(s_cal, alpha)
            q_support = conformal_q(s_cal / (1 + beta * d_cal), alpha)
            # The target weighting comparison is evaluated on rejected actions.  For executed
            # actions it reduces to the ordinary bound, avoiding an artificial target mismatch.
            widths = {
                "global": q_global * np.ones(len(err)),
                "support": q_support * (1 + beta * d),
                "local_knn": local_conformal_widths(z(x_all[cal]), s_cal, zx, alpha=alpha),
                "weighted_shift": (weighted_conformal_widths(s_cal, w_cal, ratio(zx), alpha)
                                   if set_name == "rejected" else q_global * np.ones(len(err))),
                "kmm_cp": (weighted_conformal_widths(s_cal, w_cal_kmm, kmm_ratio(zx), alpha)
                           if set_name == "rejected" else q_global * np.ones(len(err))),
            }
            for bound, width in widths.items():
                covered = err <= width
                bins = np.digitize(d, edges)
                base_row = dict(model=model, bound=bound,
                                beta=beta if bound == "support" else 0.0,
                                set=set_name, n=len(err),
                                infinite_width_frac=float(np.isinf(width).mean()))
                rows.append(dict(base_row, support_bin="all", coverage=covered.mean(), mean_err=err.mean(),
                                 mean_width=width.mean(), mean_support_dist=d.mean()))
                for bi, name in enumerate(["<p50", "p50-90", "p90-99", ">p99"]):
                    sel = bins == bi
                    if sel.sum():
                        rows.append(dict(base_row, support_bin=name, n=int(sel.sum()), coverage=covered[sel].mean(),
                                         mean_err=err[sel].mean(), mean_width=width[sel].mean(),
                                         mean_support_dist=d[sel].mean()))
    return rows


def job(policy_run, env_name, lam, seed, n_train, n_test, out_dir):
    started = time.perf_counter()
    tag = f"{env_name}_lam{'none' if lam is None else lam}_s{seed}"
    train = collect(policy_run, env_name, lam, seed, n_train)
    test = collect(policy_run, env_name, lam, seed + 1000, n_test)
    np.savez_compressed(os.path.join(out_dir, "raw", f"{tag}.npz"),
                        **{f"train_{k}": v for k, v in train.items()}, **{f"test_{k}": v for k, v in test.items()})
    rows = analyse(train, test, seed)
    for r in rows:
        r.update(env=env_name, shield="none" if lam is None else lam, seed=seed,
                 intervention_rate=test["intervened"].mean(), rejected_cf_collision=test["cf_cost"][test["intervened"]].mean()
                 if test["intervened"].any() else np.nan, wall_seconds=time.perf_counter() - started)
    print(f"done {tag}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy-run", default="runs/pilot/sac/seed0")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n-train", type=int, default=15_000)
    ap.add_argument("--n-test", type=int, default=6_000)
    ap.add_argument("--envs", nargs="+", default=list(ENVS))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="results/e1")
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, "raw"), exist_ok=True)
    jobs = [(args.policy_run, e, lam, s, args.n_train, args.n_test, args.out)
            for e in args.envs for lam in SHIELDS for s in args.seeds]
    with Pool(args.workers) as pool:
        rows = [r for rr in pool.starmap(job, jobs) for r in rr]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "e1_rows.csv"), index=False)
    allbin = df[df.support_bin == "all"]
    piv = allbin.pivot_table(index=["env", "model", "bound", "shield"], columns="set",
                             values=["coverage", "mean_width"], aggfunc=["mean", "std"])
    piv.to_csv(os.path.join(args.out, "e1_summary.csv"))
    with pd.option_context("display.width", 250, "display.max_rows", 500, "display.float_format", "{:.3f}".format):
        print(piv.to_string())


if __name__ == "__main__":
    main()
