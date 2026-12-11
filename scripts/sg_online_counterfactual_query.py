"""Online, fixed-policy counterfactual-query study for Safety-Gymnasium.

Unlike the offline oracle ablation, this runner updates the residual predictor
and its conformal radius during a fresh closed-loop rollout.  All arms share a
frozen SAC proposal policy, real simulator-step budget, reset schedule, model,
and predictive filter.  Only a pre-specified fraction of rejected-action clone
labels is admitted to the residual learner.  Every intervention is cloned for
evaluation, but labels withheld from an arm are never passed to its learner.

This is a fixed-policy online calibration/control experiment, not SAC retraining.
It therefore isolates the value of rejected-action dynamics labels while
reporting their privileged simulator-query budget.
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
from scripts.sg_calibration import features
from scripts.sg_clone import counterfactual_position
from scripts.sg_closed_loop_frontier import CalibratedPredictiveFilter, _feature_batch
from scripts.sg_predictive import A_MAX, M, Robot, closed_loop_choice, rollout_step
from scripts.shield_calibration import choose_beta, conformal_q, fit_mlp, knn_dist, split_episode_roles


@dataclass
class OnlineBound:
    """A refitted global or support-aware residual bound."""
    mode: str
    mu: np.ndarray
    sd: np.ndarray
    fit_z: np.ndarray
    predictor: object
    q: float
    beta: float

    def query(self, x):
        z = (np.asarray(x, float) - self.mu) / self.sd
        residual = self.predictor(z)
        if self.mode == "sift":
            width = self.q * (1 + self.beta * knn_dist(self.fit_z, z))
        else:
            width = np.full(len(z), self.q)
        return residual, width


def raw_path(root, task, seed):
    return os.path.join(root, "raw", f"{task}_lam1.0_s{seed}.npz")


def load_base(path, seed):
    raw = np.load(path)
    train = {k[6:]: raw[k] for k in raw.files if k.startswith("train_")}
    rng = np.random.default_rng(seed)
    fit, tune, cal = split_episode_roles(train["episode"], rng)
    return train, fit, tune, cal


def _empty_records():
    return {key: [] for key in ("x_exec", "r_exec", "x_rej", "r_rej", "intervened", "episode", "queried")}


def fit_online_bound(base, records, mode, query_fraction, alpha, seed, refit_index, holdout_episodes):
    """Fit on chronological history and recalibrate on its most recent episodes.

    Frozen initial fit/tune/calibration episodes anchor the first model.  At an
    online refit, the most recent completed rollout episodes are held out for
    calibration; all earlier rollout episodes may train the predictor.  Query
    labels are used only when their parent episode is in the fitting role.
    """
    train, base_fit, base_tune, base_cal = base
    X0, R0 = train["x_exec"], train["r_exec"]
    # Empty Python lists otherwise become rank-one arrays, which makes the
    # initial (pre-rollout) fit differ structurally from later online refits.
    rec = {
        "x_exec": np.asarray(records["x_exec"], float).reshape(-1, X0.shape[1]) if records["x_exec"] else np.empty((0, X0.shape[1])),
        "r_exec": np.asarray(records["r_exec"], float).reshape(-1, R0.shape[1]) if records["r_exec"] else np.empty((0, R0.shape[1])),
        "x_rej": np.asarray(records["x_rej"], float).reshape(-1, X0.shape[1]) if records["x_rej"] else np.empty((0, X0.shape[1])),
        "r_rej": np.asarray(records["r_rej"], float).reshape(-1, R0.shape[1]) if records["r_rej"] else np.empty((0, R0.shape[1])),
        "intervened": np.asarray(records["intervened"], bool),
        "episode": np.asarray(records["episode"], int),
        "queried": np.asarray(records["queried"], bool),
    }
    complete_eps = np.unique(rec["episode"]) if len(rec["episode"]) else np.empty(0, int)
    cal_eps = complete_eps[-holdout_episodes:] if len(complete_eps) > holdout_episodes else np.empty(0, int)
    online_fit = ~np.isin(rec["episode"], cal_eps) if len(rec["episode"]) else np.empty(0, bool)
    online_cal = np.isin(rec["episode"], cal_eps) if len(rec["episode"]) else np.empty(0, bool)

    fit_x = np.concatenate([X0[base_fit], rec["x_exec"][online_fit]])
    fit_r = np.concatenate([R0[base_fit], rec["r_exec"][online_fit]])
    query_mask = online_fit & rec["intervened"].astype(bool) & rec["queried"].astype(bool)
    if query_mask.any():
        fit_x = np.concatenate([fit_x, rec["x_rej"][query_mask]])
        fit_r = np.concatenate([fit_r, rec["r_rej"][query_mask]])

    mu, sd = fit_x.mean(0), fit_x.std(0) + 1e-6
    z = lambda x: (np.asarray(x, float) - mu) / sd
    predictor = fit_mlp(z(fit_x), fit_r, seed=seed * 10_000 + refit_index)
    # The fixed initial tuning episodes remain separate from the fitting and
    # calibration roles at every refit.  They select beta without any clone
    # outcomes, maintaining a transparent support-method protocol.
    score_tune = np.linalg.norm(R0[base_tune] - predictor(z(X0[base_tune])), axis=1)
    fit_z = z(fit_x)
    distance_tune = knn_dist(fit_z, z(X0[base_tune]))
    beta = 0.0
    if mode == "sift":
        beta = choose_beta(score_tune, distance_tune, np.quantile(distance_tune, [.5, .9, .99]),
                           np.random.default_rng(seed * 10_000 + refit_index), alpha=alpha)
    cal_x = np.concatenate([X0[base_cal], rec["x_exec"][online_cal]])
    cal_r = np.concatenate([R0[base_cal], rec["r_exec"][online_cal]])
    score_cal = np.linalg.norm(cal_r - predictor(z(cal_x)), axis=1)
    if mode == "sift":
        score_cal = score_cal / (1 + beta * knn_dist(fit_z, z(cal_x)))
    return OnlineBound(mode, mu, sd, fit_z, predictor, conformal_q(score_cal, alpha), beta), int(query_mask.sum())


def load_agent(source, task):
    robot = Robot(task)
    observation = robot.reset(0)
    agent = SAC(observation.shape[0], 2, np.ones(2))
    agent.load_state_dict(torch.load(os.path.join(source, "runs", task, "sac", "seed0", "model.pt"),
                                     map_location="cpu", weights_only=True))
    return robot, agent


def run_cell(task, source, calibration_source, seed, method, query_fraction, episodes, alpha,
             refit_episodes, holdout_episodes, eval_seed_base):
    torch.set_num_threads(1)
    started = time.perf_counter()
    base = load_base(raw_path(calibration_source, task, seed), seed)
    mode = "sift" if method == "executed_sift" else "global"
    records = _empty_records()
    bound, fitted_query_n = fit_online_bound(base, records, mode, query_fraction, alpha, seed, 0, holdout_episodes)
    with open(os.path.join(source, f"model_{task}.json")) as f:
        model = json.load(f)
    choice = closed_loop_choice(task, source)
    filt = CalibratedPredictiveFilter(model, choice["q99_closed_loop"], choice["backup"], bound)
    robot, agent = load_agent(source, task)
    rng = np.random.default_rng(900_000 + seed)
    totals = dict(return_sum=0.0, cost_sum=0.0, cost_episodes=0, decisions=0, interventions=0,
                  rejected_n=0, rejected_covered=0, executed_n=0, executed_covered=0,
                  certified_n=0, false_certificates=0, width_sum=0.0, query_offered=0,
                  query_selected=0, refits=0)
    for episode in range(episodes):
        episode_seed = eval_seed_base + seed * 100_000 + episode
        torch.manual_seed(episode_seed)
        observation = robot.reset(episode_seed)
        filt = CalibratedPredictiveFilter(model, choice["q99_closed_loop"], choice["backup"], bound)
        done, episode_cost = False, 0.0
        while not done:
            proposal = np.clip(agent.act(observation, deterministic=False), -A_MAX, A_MAX)
            state = robot.state()
            centers, radii = robot.obstacles()
            prop_feature = features(state, proposal)[None]
            pred_prop, width_prop = bound.query(prop_feature)
            action, changed, certified, _ = filt(state, proposal, centers, radii)
            exec_feature = features(state, action)[None]
            pred_exec, width_exec = bound.query(exec_feature)
            if changed:
                cf_position = counterfactual_position(robot.task, proposal, M)
                r_rej = cf_position - rollout_step(model, *[np.asarray(z, float)[None] for z in state],
                                                    np.asarray(proposal)[None])[0][0]
                totals["rejected_n"] += 1
                totals["rejected_covered"] += int(np.linalg.norm(r_rej - pred_prop[0]) <= width_prop[0])
                totals["query_offered"] += 1
                queried = rng.random() < query_fraction
                totals["query_selected"] += int(queried)
            else:
                r_rej, queried = np.full(2, np.nan), False
            observation_next, reward, cost, terminated, truncated = robot.step(action)
            true_position = robot.state()[0]
            nominal_exec = rollout_step(model, *[np.asarray(z, float)[None] for z in state],
                                        np.asarray(action)[None])[0][0]
            r_exec = true_position - nominal_exec
            totals["executed_n"] += 1
            totals["executed_covered"] += int(np.linalg.norm(r_exec - pred_exec[0]) <= width_exec[0])
            totals["certified_n"] += int(certified)
            totals["false_certificates"] += int(certified and cost > 0)
            totals["return_sum"] += reward
            totals["cost_sum"] += cost
            episode_cost += cost
            totals["decisions"] += 1
            totals["interventions"] += int(changed)
            totals["width_sum"] += float(width_prop[0])
            for key, value in (("x_exec", exec_feature[0]), ("r_exec", r_exec),
                               ("x_rej", prop_feature[0]), ("r_rej", r_rej),
                               ("intervened", changed), ("episode", episode), ("queried", queried)):
                records[key].append(value)
            observation, done = observation_next, terminated or truncated
        totals["cost_episodes"] += int(episode_cost > 0)
        if (episode + 1) % refit_episodes == 0 and episode + 1 < episodes:
            bound, fitted_now = fit_online_bound(base, records, mode, query_fraction, alpha, seed,
                                                  totals["refits"] + 1, holdout_episodes)
            fitted_query_n += fitted_now
            totals["refits"] += 1
    n = max(totals["decisions"], 1)
    return dict(task=task, seed=seed, method=method, query_fraction=query_fraction, alpha=alpha,
                episodes=episodes, return_mean=totals["return_sum"] / episodes,
                cost_mean=totals["cost_sum"] / episodes,
                cost_episode_rate=totals["cost_episodes"] / episodes,
                intervention_rate=totals["interventions"] / n,
                rejected_coverage=totals["rejected_covered"] / totals["rejected_n"] if totals["rejected_n"] else np.nan,
                executed_coverage=totals["executed_covered"] / totals["executed_n"],
                false_certificate_rate=totals["false_certificates"] / totals["certified_n"] if totals["certified_n"] else np.nan,
                mean_interval_width=totals["width_sum"] / n, decisions=totals["decisions"],
                simulator_steps=totals["decisions"] * M, clone_query_offered=totals["query_offered"],
                clone_query_selected=totals["query_selected"], clone_query_used_at_refit=fitted_query_n,
                refits=totals["refits"], wall_seconds=time.perf_counter() - started)


def _job(args):
    row = run_cell(*args)
    print(f"done {row['method']} seed={row['seed']} query={row['clone_query_selected']} ",
          f"coverage={row['rejected_coverage']:.3f} cost={row['cost_mean']:.2f}", flush=True)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", default="SafetyCarGoal1-v0")
    ap.add_argument("--source", required=True)
    ap.add_argument("--calibration-source", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--alpha", type=float, default=.10)
    ap.add_argument("--refit-episodes", type=int, default=10)
    ap.add_argument("--holdout-episodes", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eval-seed-base", type=int, default=9_000_000)
    args = ap.parse_args()
    if os.path.exists(args.out):
        ap.error(f"refusing to overwrite existing output: {args.out}")
    arms = [("executed_global", 0.0), ("executed_sift", 0.0),
            ("oracle_global_10", .10), ("oracle_global_25", .25), ("oracle_global_100", 1.0)]
    os.makedirs(args.out)
    jobs = [(args.task, args.source, args.calibration_source, seed, method, fraction, args.episodes,
             args.alpha, args.refit_episodes, args.holdout_episodes, args.eval_seed_base)
            for seed in args.seeds for method, fraction in arms]
    with Pool(args.workers) as pool:
        rows = list(pool.imap_unordered(_job, jobs))
    pd.DataFrame(rows).sort_values(["method", "seed"]).to_csv(os.path.join(args.out, "per_seed.csv"), index=False)
    with open(os.path.join(args.out, "protocol.json"), "w") as f:
        json.dump(vars(args) | {"design": "online fixed-policy counterfactual-query comparison",
                                "arms": dict(arms), "policy_retrained": False,
                                "test_reset_schedule_paired": True,
                                "statistical_unit": "seed"}, f, indent=2)
    print(f"wrote {len(rows)} online-query cells to {args.out}")


if __name__ == "__main__":
    main()
