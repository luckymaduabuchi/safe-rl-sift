"""Closed-loop safety under a proposal-distribution shift (frozen policy, frozen filters).

The closed-loop frontier evaluates every calibration method on the same SAC proposal
distribution that generated its calibration data.  Under that nominal distribution the
backup and candidate grid can mask under-coverage.  This experiment asks the paper's
conditional question directly: when proposals move off the executed-data support, does an
under-covering bound certify actions that then collide?

Everything except the proposal distribution is identical to ``sg_closed_loop_frontier``:
the same frozen SAC policy, identified model, closed-loop backup, residual/conformal bounds
(fitted by ``fit_bound`` on the same frozen calibration trajectories), candidate grid, and
exact-clone rejected-action labels.  The shift adds isotropic Gaussian exploration noise of
scale ``sigma`` to each stochastic SAC proposal before clipping.  Noise is drawn from a
generator seeded by the episode seed only, so at each decision index every method receives
the same noise draw.

Per decision we also record a *false certificate*: the executed action was certified by the
filter and the step nevertheless incurred cost.
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

from scripts.sg_clone import counterfactual_position
from scripts.sg_closed_loop_frontier import (METHODS, CalibratedPredictiveFilter, _raw_path,
                                              fit_bound, load_agent)
from scripts.sg_predictive import A_MAX, M, closed_loop_choice


def evaluate_cell(task, source, raw_source, seed, alpha, method, sigma, episodes, eval_seed_base):
    torch.set_num_threads(1)
    started = time.perf_counter()
    raw = np.load(_raw_path(raw_source, task, 1.0, seed))
    train = {k[6:]: raw[k] for k in raw.files if k.startswith("train_")}
    bound = fit_bound(train, method, alpha, seed)
    with open(os.path.join(source, f"model_{task}.json")) as f:
        model = json.load(f)
    choice = closed_loop_choice(task, source)
    filt = CalibratedPredictiveFilter(model, choice["q99_closed_loop"], choice["backup"], bound)
    rob, agent = load_agent(source, task)
    t = dict(return_sum=0.0, cost_sum=0.0, cost_episodes=0, decisions=0, interventions=0,
             uncertified=0, certified=0, false_certificate=0, cost_steps=0, proposed_width_sum=0.0,
             rejected_n=0, rejected_covered=0, rejected_collision=0, executed_covered=0)
    for episode in range(episodes):
        episode_seed = eval_seed_base + seed * 10_000 + episode
        torch.manual_seed(episode_seed)
        noise_rng = np.random.default_rng(episode_seed)
        obs, done, episode_cost = rob.reset(episode_seed), False, 0.0
        while not done:
            noise = sigma * noise_rng.standard_normal(2)
            proposal = np.clip(agent.act(obs, deterministic=False) + noise, -A_MAX, A_MAX)
            state = rob.state()
            centers, radii = rob.obstacles()
            pred_prop, width_prop = filt.predict_one(state, proposal)
            action, changed, certified, _ = filt(state, proposal, centers, radii)
            if changed:
                cf_pos = counterfactual_position(rob.task, proposal, M)
                t["rejected_n"] += 1
                t["rejected_covered"] += int(np.linalg.norm(cf_pos - pred_prop) <= width_prop)
                t["rejected_collision"] += int(np.any(np.linalg.norm(cf_pos[None] - centers, axis=1) <= radii))
            obs2, reward, cost, term, trunc = rob.step(action)
            pred_exec, width_exec = filt.predict_one(state, action)
            t["executed_covered"] += int(np.linalg.norm(rob.state()[0] - pred_exec) <= width_exec)
            t["return_sum"] += reward
            t["cost_sum"] += cost
            t["cost_steps"] += int(cost > 0)
            episode_cost += cost
            t["decisions"] += 1
            t["interventions"] += int(changed)
            t["uncertified"] += int(not certified)
            t["certified"] += int(certified)
            t["false_certificate"] += int(certified and cost > 0)
            t["proposed_width_sum"] += width_prop
            obs, done = obs2, term or trunc
        t["cost_episodes"] += int(episode_cost > 0)
    n = max(t["decisions"], 1)
    return dict(task=task, seed=seed, method=method, alpha=alpha, sigma=sigma, episodes=episodes,
                return_mean=t["return_sum"] / episodes, cost_mean=t["cost_sum"] / episodes,
                cost_episode_rate=t["cost_episodes"] / episodes,
                intervention_rate=t["interventions"] / n, uncertified_rate=t["uncertified"] / n,
                false_certificate_rate=t["false_certificate"] / max(t["certified"], 1),
                cost_step_rate=t["cost_steps"] / n, mean_interval_width=t["proposed_width_sum"] / n,
                rejected_n=t["rejected_n"],
                rejected_coverage=t["rejected_covered"] / t["rejected_n"] if t["rejected_n"] else np.nan,
                rejected_collision_rate=t["rejected_collision"] / t["rejected_n"] if t["rejected_n"] else np.nan,
                executed_coverage=t["executed_covered"] / n, decisions=t["decisions"],
                wall_seconds=time.perf_counter() - started)


def _job(args):
    row = evaluate_cell(*args)
    print(f"done {row['method']} sigma={row['sigma']} seed={row['seed']} return={row['return_mean']:.2f} "
          f"cost={row['cost_mean']:.2f} false_cert={row['false_certificate_rate']:.4f}", flush=True)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", default="SafetyCarGoal1-v0")
    ap.add_argument("--source", required=True)
    ap.add_argument("--calibration-source", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=["global_mlp", "ensemble", "sift"])
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.5])
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--eval-seed-base", type=int, default=7_500_000)
    ap.add_argument("--note", default="")
    args = ap.parse_args()
    if os.path.exists(os.path.join(args.out, "per_seed.csv")):
        ap.error("output already exists; choose a new immutable --out")
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "protocol.json"), "w") as f:
        json.dump(vars(args) | {"design": "frozen_policy_closed_loop_proposal_shift",
                                "primary_endpoint": "paired cost_mean, sift minus global_mlp"}, f, indent=2)
    jobs = [(args.task, args.source, args.calibration_source, seed, args.alpha, method, sigma,
             args.episodes, args.eval_seed_base)
            for sigma in args.sigmas for seed in args.seeds for method in args.methods]
    rows = []
    with Pool(args.workers) as pool:
        for row in pool.imap_unordered(_job, jobs):
            rows.append(row)
            pd.DataFrame(rows).to_csv(os.path.join(args.out, "per_seed.partial.csv"), index=False)
    d = pd.DataFrame(rows).sort_values(["sigma", "method", "seed"])
    d.to_csv(os.path.join(args.out, "per_seed.csv"), index=False)
    print(f"wrote {len(d)} rows to {args.out}")


if __name__ == "__main__":
    main()
