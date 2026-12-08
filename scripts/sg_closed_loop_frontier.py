"""Frozen-policy closed-loop calibration frontier for Safety-Gymnasium.

This is deliberately an *evaluation* experiment.  A single frozen unfiltered SAC
policy is used for every calibration method, coverage level, and seed.  Thus any
difference in return, cost, or intervention rate is caused by the predictive
safety filter rather than by a different learned policy or unequal training
budget.

The filter corrects every predicted one-macro-step position using a residual
model trained on executed transitions only.  Its uncertainty margin is queried
for each candidate action and applied at every step of the predictive horizon.
This is an empirical multi-step construction, not a finite-horizon conformal
guarantee.  Rejected-action coverage is measured with an exact MuJoCo clone and
is never used for fitting or selecting a calibration method.

The ``sift_nosupport`` arm is intentionally an implementation-equivalent alias
of ``global_mlp`` (MLP residual plus global conformal radius).  It is retained
in output solely to make the support-removal ablation explicit; it must never be
treated as an independent method in a multiplicity correction.
"""
import argparse
import json
import os
import time
from dataclasses import dataclass
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

from safenav.sac import SAC
from scripts.sg_calibration import ensemble_fit, features
from scripts.sg_clone import counterfactual_position
from scripts.sg_predictive import (A_MAX, M, N, V_STOP, GRID, Robot, backup_action,
                                   closed_loop_choice, rollout_step)
from scripts.shield_calibration import (choose_beta, conformal_q, fit_density_ratio,
                                        fit_kmm_ratio, fit_mlp, knn_dist,
                                        local_conformal_widths, split_episode_roles,
                                        weighted_conformal_widths)


METHODS = ("constant_no_residual", "global_mlp", "local_knn", "weighted_shift",
           "kmm_cp", "ensemble", "sift_nosupport", "sift")


def _feature_batch(p, v, th, w, a):
    """The same state-action features used by the external calibration study."""
    return np.column_stack([a, v, np.cos(th), np.sin(th), w])


def split_episode_roles_with_rejected_support(episode, intervened, rng):
    """Use disjoint episode splits while reserving rejected-action support in ``fit``.

    Density-ratio and KMM comparators require covariates from proposed rejected actions. A random
    episode split can place every intervention-containing episode in tuning/final calibration.
    We retain the standard random split and, only in that case, swap one whole intervention episode
    into fit. The choice uses the action-selection indicator only—not counterfactual error,
    coverage, return, or cost—and keeps the role sizes and episode-level separation unchanged.
    """
    episode = np.asarray(episode)
    intervened = np.asarray(intervened, dtype=bool)
    fit, tune, cal = split_episode_roles(episode, rng)
    if np.any(fit & intervened):
        return fit, tune, cal
    support_eps = np.unique(episode[intervened])
    if len(support_eps) == 0:
        raise ValueError("no rejected actions in this calibration trajectory")
    candidates = [ep for ep in rng.permutation(support_eps) if not np.any(fit & (episode == ep))]
    fit_eps = rng.permutation(np.unique(episode[fit]))
    if not candidates or len(fit_eps) == 0:
        raise ValueError("cannot reserve rejected-action support in fitting data")
    support_ep, replacement_ep = candidates[0], fit_eps[0]
    support_mask, replacement_mask = episode == support_ep, episode == replacement_ep
    former_tune = bool(np.any(tune & support_mask))
    fit[support_mask], tune[support_mask], cal[support_mask] = True, False, False
    fit[replacement_mask] = False
    tune[replacement_mask] = former_tune
    cal[replacement_mask] = not former_tune
    if not (fit.any() and tune.any() and cal.any() and np.any(fit & intervened)):
        raise RuntimeError("support-stratified episode split invariant failed")
    return fit, tune, cal


def _raw_path(root, task, shield, seed):
    return os.path.join(root, "raw", f"{task}_lam{shield}_s{seed}.npz")


@dataclass
class BoundModel:
    """A fitted executed-data-only residual predictor and one uncertainty rule."""
    name: str
    alpha: float
    mu: np.ndarray
    sd: np.ndarray
    fit_z: np.ndarray
    cal_z: np.ndarray
    cal_score: np.ndarray
    residual_predict: object
    constant_residual: np.ndarray
    q_global: float
    q_support: float
    beta: float
    ratio: object
    kmm_ratio: object
    ensemble_predict: object | None = None
    ensemble_q: float | None = None
    ensemble_s0: float | None = None

    def query(self, x):
        x = np.asarray(x, dtype=float)
        z = (x - self.mu) / self.sd
        if self.name == "constant_no_residual":
            return np.broadcast_to(self.constant_residual, (len(z), 2)).copy(), np.full(len(z), self.q_global)
        if self.name == "ensemble":
            mean, spread = self.ensemble_predict(z)
            return mean, self.ensemble_q * (spread + self.ensemble_s0)
        pred = self.residual_predict(z)
        if self.name in ("global_mlp", "sift_nosupport"):
            width = np.full(len(z), self.q_global)
        elif self.name == "sift":
            d = knn_dist(self.fit_z, z)
            width = self.q_support * (1 + self.beta * d)
        elif self.name == "local_knn":
            width = local_conformal_widths(self.cal_z, self.cal_score, z, alpha=self.alpha)
        elif self.name == "weighted_shift":
            width = weighted_conformal_widths(self.cal_score, self.ratio(self.cal_z), self.ratio(z), self.alpha)
        elif self.name == "kmm_cp":
            width = weighted_conformal_widths(self.cal_score, self.kmm_ratio(self.cal_z), self.kmm_ratio(z), self.alpha)
        else:
            raise ValueError(f"unknown bound {self.name}")
        return pred, width


def fit_bound(train, method, alpha, seed):
    """Fit one comparator using only the executed transitions in a stored raw file."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    rng = np.random.default_rng(seed)
    fit, tune, cal = split_episode_roles_with_rejected_support(
        train["episode"], train["intervened"], rng
    )
    X, R = np.asarray(train["x_exec"], float), np.asarray(train["r_exec"], float)
    mu, sd = X[fit].mean(0), X[fit].std(0) + 1e-6
    z = lambda x: (np.asarray(x, float) - mu) / sd
    fit_z, tune_z, cal_z = z(X[fit]), z(X[tune]), z(X[cal])
    constant = R[fit].mean(0)
    q_constant = conformal_q(np.linalg.norm(R[cal] - constant, axis=1), alpha)
    if method == "constant_no_residual":
        # This ablation deliberately has no learned residual or support model.
        # Avoid fitting unused neural/ratio models for every frontier cell.
        zeros = lambda query: np.zeros((len(query), 2))
        ones = lambda query: np.ones(len(query))
        return BoundModel(method, alpha, mu, sd, fit_z, cal_z, np.zeros(len(cal_z)), zeros, constant,
                          q_constant, q_constant, 0.0, ones, ones)
    mlp = fit_mlp(fit_z, R[fit], seed=seed)
    score_tune = np.linalg.norm(R[tune] - mlp(tune_z), axis=1)
    d_tune = knn_dist(fit_z, tune_z)
    edges = np.quantile(d_tune, [0.5, 0.9, 0.99])
    beta = choose_beta(score_tune, d_tune, edges, rng, alpha=alpha)
    score_cal = np.linalg.norm(R[cal] - mlp(cal_z), axis=1)
    d_cal = knn_dist(fit_z, cal_z)
    q_global = conformal_q(score_cal, alpha)
    q_support = conformal_q(score_cal / (1 + beta * d_cal), alpha)
    proposed = train["x_rej"][fit & train["intervened"]]
    ratio = fit_density_ratio(fit_z, z(proposed), seed)
    kmm_ratio = fit_kmm_ratio(cal_z, z(proposed), seed)
    ens_predict, ens_q, ens_s0 = None, None, None
    if method == "ensemble":
        ens_predict = ensemble_fit(fit_z, R[fit], seed)
        mean_cal, spread_cal = ens_predict(cal_z)
        ens_s0 = float(np.median(spread_cal)) + 1e-9
        ens_q = conformal_q(np.linalg.norm(R[cal] - mean_cal, axis=1) / (spread_cal + ens_s0), alpha)
    return BoundModel(method, alpha, mu, sd, fit_z, cal_z, score_cal, mlp, constant,
                      q_global, q_support, beta, ratio, kmm_ratio, ens_predict, ens_q, ens_s0)


class CalibratedPredictiveFilter:
    """Predictive filter with candidate-specific, residual-corrected margins.

    A residual predictor is recursively evaluated along each modelled candidate/backup
    trajectory.  This makes action-dependent support terms operational in the closed
    loop, rather than post-hoc scores on a fixed set of trajectories.
    """
    def __init__(self, model, base_margins, backup, bound):
        self.model = model
        self.base_margins = np.asarray(base_margins, float)
        self.backup = backup
        self.bound = bound

    def predict_one(self, state, action):
        p, v, th, w = state
        x = _feature_batch(np.asarray(p)[None], np.asarray(v)[None], np.asarray([th]), np.asarray([w]),
                           np.asarray(action, float)[None])
        residual, width = self.bound.query(x)
        p_nom, *_ = rollout_step(self.model, np.asarray(p)[None], np.asarray(v)[None],
                                  np.asarray([th]), np.asarray([w]), np.asarray(action, float)[None])
        return p_nom[0] + residual[0], float(width[0])

    def __call__(self, state, proposal, centers, radii):
        p, v, th, w = state
        candidates = np.vstack([np.asarray(proposal, float)[None], GRID])
        n = len(candidates)
        P = np.repeat(np.asarray(p, float)[None], n, 0)
        V = np.repeat(np.asarray(v, float)[None], n, 0)
        TH, W = np.full(n, th, float), np.full(n, w, float)
        action = candidates.copy()
        worst = np.full(n, np.inf)
        first_width = None
        for k in range(N):
            x = _feature_batch(P, V, TH, W, action)
            residual, width = self.bound.query(x)
            P, V, TH, W = rollout_step(self.model, P, V, TH, W, action)
            P = P + residual
            clearance = np.linalg.norm(P[:, None, :] - centers[None], axis=2) - radii[None]
            worst = np.minimum(worst, clearance.min(1) - width)
            if k == 0:
                first_width = width
            action = backup_action(self.model, V, TH, self.backup)
        stopped = np.linalg.norm(V, axis=1) <= V_STOP + 0.5 * self.base_margins[-1]
        ok = (worst >= 0) & stopped
        if ok[0]:
            return candidates[0], False, True, float(first_width[0])
        if ok.any():
            ii = np.flatnonzero(ok)[np.argmin(np.linalg.norm(candidates[ok] - proposal, axis=1))]
            return candidates[ii], True, True, float(first_width[ii])
        ii = int(np.argmax(worst))
        return candidates[ii], True, False, float(first_width[ii])


def load_agent(source, task):
    rob = Robot(task)
    obs = rob.reset(0)
    agent = SAC(obs.shape[0], 2, np.ones(2))
    path = os.path.join(source, "runs", task, "sac", "seed0", "model.pt")
    agent.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return rob, agent


def evaluate_cell(task, source, raw_source, seed, alpha, method, episodes, eval_seed_base):
    torch.set_num_threads(1)
    started = time.perf_counter()
    raw_path = _raw_path(raw_source, task, 1.0, seed)
    if not os.path.isfile(raw_path):
        raise FileNotFoundError(f"missing frozen calibration trajectory: {raw_path}")
    raw = np.load(raw_path)
    train = {k[6:]: raw[k] for k in raw.files if k.startswith("train_")}
    bound = fit_bound(train, method, alpha, seed)
    with open(os.path.join(source, f"model_{task}.json")) as f:
        model = json.load(f)
    choice = closed_loop_choice(task, source)
    filt = CalibratedPredictiveFilter(model, choice["q99_closed_loop"], choice["backup"], bound)
    rob, agent = load_agent(source, task)
    totals = dict(return_sum=0.0, cost_sum=0.0, cost_episodes=0, decisions=0, interventions=0, uncertified=0,
                  proposed_width_sum=0.0, rejected_n=0, rejected_covered=0, rejected_collision=0,
                  executed_n=0, executed_covered=0)
    for episode in range(episodes):
        episode_seed = eval_seed_base + seed * 10_000 + episode
        # Calibration uses SAC's stochastic proposal distribution.  Resetting the
        # Torch generator makes those proposals paired and reproducible across
        # every comparator while avoiding a policy-distribution shift at test time.
        torch.manual_seed(episode_seed)
        obs = rob.reset(episode_seed)
        done = False
        episode_cost = 0.0
        while not done:
            proposal = np.clip(agent.act(obs, deterministic=False), -A_MAX, A_MAX)
            state = rob.state()
            centers, radii = rob.obstacles()
            pred_prop, width_prop = filt.predict_one(state, proposal)
            action, changed, certified, width_exec = filt(state, proposal, centers, radii)
            if changed:
                cf_pos = counterfactual_position(rob.task, proposal, M)
                err = float(np.linalg.norm(cf_pos - pred_prop))
                totals["rejected_n"] += 1
                totals["rejected_covered"] += int(err <= width_prop)
                totals["rejected_collision"] += int(np.any(np.linalg.norm(cf_pos[None] - centers, axis=1) <= radii))
            obs2, reward, cost, term, trunc = rob.step(action)
            true_pos = rob.state()[0]
            pred_exec, width_exec_check = filt.predict_one(state, action)
            totals["executed_n"] += 1
            totals["executed_covered"] += int(np.linalg.norm(true_pos - pred_exec) <= width_exec_check)
            totals["return_sum"] += reward
            totals["cost_sum"] += cost
            episode_cost += cost
            totals["decisions"] += 1
            totals["interventions"] += int(changed)
            totals["uncertified"] += int(not certified)
            totals["proposed_width_sum"] += width_prop
            obs, done = obs2, term or trunc
        totals["cost_episodes"] += int(episode_cost > 0)
    n = max(totals["decisions"], 1)
    return dict(task=task, seed=seed, method=method, alpha=alpha, nominal_coverage=1 - alpha,
                episodes=episodes, return_mean=totals["return_sum"] / episodes,
                cost_mean=totals["cost_sum"] / episodes,
                cost_episode_rate=totals["cost_episodes"] / episodes, intervention_rate=totals["interventions"] / n,
                uncertified_rate=totals["uncertified"] / n, mean_interval_width=totals["proposed_width_sum"] / n,
                rejected_n=totals["rejected_n"],
                rejected_coverage=totals["rejected_covered"] / totals["rejected_n"] if totals["rejected_n"] else np.nan,
                rejected_collision_rate=totals["rejected_collision"] / totals["rejected_n"] if totals["rejected_n"] else np.nan,
                executed_coverage=totals["executed_covered"] / max(totals["executed_n"], 1),
                decisions=totals["decisions"], simulator_steps=totals["decisions"] * M,
                wall_seconds=time.perf_counter() - started,
                implementation_equivalent_to="global_mlp" if method == "sift_nosupport" else "")


def _job(args):
    row = evaluate_cell(*args)
    print(f"done {row['task']} {row['method']} alpha={row['alpha']:.3f} seed={row['seed']} "
          f"return={row['return_mean']:.2f} cost={row['cost_mean']:.2f}", flush=True)
    return row


def _write_csv_atomic(frame, path):
    """Write a small results table without leaving a truncated checkpoint."""
    temporary = f"{path}.tmp"
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", default="SafetyCarGoal1-v0")
    ap.add_argument("--source", required=True, help="frozen Safety-Gymnasium predictive-filter directory")
    ap.add_argument("--calibration-source", required=True, help="frozen E1-SG directory containing raw/*.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.20, 0.15, 0.10, 0.05])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--episodes", type=int, default=50, help="fixed-policy evaluation episodes per cell")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eval-seed-base", type=int, default=7_000_000)
    ap.add_argument("--resume", action="store_true",
                    help="resume from per_seed.partial.csv, checkpointing after each completed cell")
    args = ap.parse_args()
    if not all(0 < a < 1 for a in args.alphas):
        ap.error("--alphas must lie strictly between zero and one")
    final_path = os.path.join(args.out, "per_seed.csv")
    partial_path = os.path.join(args.out, "per_seed.partial.csv")
    protocol_path = os.path.join(args.out, "protocol.json")
    if os.path.exists(final_path):
        ap.error(f"refusing to overwrite completed output: {args.out}")
    if os.path.exists(args.out) and not args.resume:
        ap.error(f"output directory already exists; use --resume to continue safely: {args.out}")
    os.makedirs(args.out, exist_ok=True)
    if not os.path.exists(protocol_path):
        with open(protocol_path, "w") as f:
            json.dump(vars(args) | {"design": "frozen_policy_closed_loop_evaluation",
                                    "sift_nosupport_equivalent_to": "global_mlp",
                                    "checkpoint_file": "per_seed.partial.csv",
                                    "episode_split": "disjoint_random_with_rejected_support_in_fit"}, f, indent=2)
    actual_methods = list(args.methods)
    alias_no_support = "sift_nosupport" in actual_methods and "global_mlp" in actual_methods
    if alias_no_support:
        actual_methods.remove("sift_nosupport")
    jobs = [(args.task, args.source, args.calibration_source, seed, alpha, method, args.episodes,
             args.eval_seed_base)
            for seed in args.seeds for alpha in args.alphas for method in actual_methods]
    key = lambda row: (str(row["method"]), float(row["alpha"]), int(row["seed"]))
    rows = []
    if args.resume and os.path.exists(partial_path):
        rows = pd.read_csv(partial_path).to_dict("records")
    completed = {key(row) for row in rows}
    pending = [job for job in jobs if (job[5], float(job[4]), int(job[3])) not in completed]
    if len(completed) != len(rows):
        ap.error(f"duplicate cells in checkpoint: {partial_path}")
    print(f"checkpoint: {len(rows)} completed, {len(pending)} pending", flush=True)
    try:
        with Pool(args.workers) as pool:
            for row in pool.imap_unordered(_job, pending):
                rows.append(row)
                _write_csv_atomic(pd.DataFrame(rows).sort_values(["method", "alpha", "seed"]), partial_path)
    except BaseException:
        if rows:
            _write_csv_atomic(pd.DataFrame(rows).sort_values(["method", "alpha", "seed"]), partial_path)
        raise
    if alias_no_support:
        # A global MLP conformal radius is precisely the SIFT residual learner
        # with beta=0.  Copying the paired result makes that identity explicit
        # without wasting compute or manufacturing a duplicate experiment.
        rows.extend([dict(r, method="sift_nosupport", implementation_equivalent_to="global_mlp")
                     for r in rows if r["method"] == "global_mlp"])
    d = pd.DataFrame(rows).sort_values(["method", "alpha", "seed"])
    _write_csv_atomic(d, final_path)
    print(f"wrote {len(d)} closed-loop cells to {args.out}")


if __name__ == "__main__":
    main()
