"""Shared-state, common-candidate certificate audit for a predictive safety filter.

At every state of one reference-filter rollout, all uncertainty methods receive
the same SAC proposal, obstacle geometry, and candidate grid.  Their selected
actions are evaluated by exact MuJoCo clones before the reference action alone
advances the environment.  This removes the ``different rejected set``
confound from a per-decision certificate comparison.

It is not a policy-performance experiment: only the reference method closes
the trajectory.  Return/cost consequences of deploying each method still need
the separate closed-loop frontier.
"""
import argparse
import json
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

from scripts.sg_clone import counterfactual_position
from scripts.sg_closed_loop_frontier import (METHODS, CalibratedPredictiveFilter,
                                              fit_bound, load_agent)
from scripts.sg_predictive import A_MAX, M, closed_loop_choice


def one(task, source, calibration_source, seed, alpha, methods, reference, episodes, seed_base):
    torch.set_num_threads(1)
    raw = np.load(os.path.join(calibration_source, "raw", f"{task}_lam1.0_s{seed}.npz"))
    train = {k[6:]: raw[k] for k in raw.files if k.startswith("train_")}
    with open(os.path.join(source, f"model_{task}.json")) as f:
        model = json.load(f)
    choice = closed_loop_choice(task, source)
    filters = {name: CalibratedPredictiveFilter(model, choice["q99_closed_loop"], choice["backup"],
                                                 fit_bound(train, name, alpha, seed))
               for name in methods}
    if reference not in filters:
        raise ValueError("reference must be one of methods")
    rob, agent = load_agent(source, task)
    totals = {m: dict(decisions=0, proposal_accepted=0, selected_certified=0, unsafe_selected=0,
                      false_certificate=0, width_sum=0.0, clones=0) for m in methods}
    ref_return = ref_cost = 0.0
    for ep in range(episodes):
        episode_seed = seed_base + seed * 100_000 + ep
        torch.manual_seed(episode_seed)
        obs, done = rob.reset(episode_seed), False
        while not done:
            proposal = np.clip(agent.act(obs, deterministic=False), -A_MAX, A_MAX)
            state, (centers, radii) = rob.state(), rob.obstacles()
            decisions = {}
            # Cache exact labels: several methods frequently choose the same grid action.
            clone_cache = {}
            for name, filt in filters.items():
                action, changed, certified, width = filt(state, proposal, centers, radii)
                key = tuple(np.round(np.asarray(action, float), 12))
                if key not in clone_cache:
                    pos = counterfactual_position(rob.task, action, M)
                    clone_cache[key] = bool(np.any(np.linalg.norm(pos[None] - centers, axis=1) <= radii))
                unsafe = clone_cache[key]
                t = totals[name]
                t["decisions"] += 1
                t["proposal_accepted"] += int((not changed) and certified)
                t["selected_certified"] += int(certified)
                t["unsafe_selected"] += int(unsafe)
                t["false_certificate"] += int(certified and unsafe)
                t["width_sum"] += width
                decisions[name] = action
            for name in methods:
                totals[name]["clones"] += len(clone_cache)
            obs, reward, cost, term, trunc = rob.step(decisions[reference])
            ref_return += reward
            ref_cost += cost
            done = term or trunc
    rows = []
    for method, t in totals.items():
        n = max(t["decisions"], 1)
        cert_n = max(t["selected_certified"], 1)
        rows.append(dict(task=task, seed=seed, alpha=alpha, reference_method=reference,
                         method=method, episodes=episodes, shared_decisions=t["decisions"],
                         proposal_accept_rate=t["proposal_accepted"] / n,
                         selected_certified_rate=t["selected_certified"] / n,
                         selected_action_unsafe_rate=t["unsafe_selected"] / n,
                         false_certificate_rate=t["false_certificate"] / cert_n,
                         mean_selected_width=t["width_sum"] / n,
                         unique_clone_evaluations=t["clones"],
                         reference_return_per_episode=ref_return / episodes,
                         reference_cost_per_episode=ref_cost / episodes,
                         interpretation="shared-state common-candidate certificate audit; not method-specific policy return/cost"))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", default="SafetyCarGoal1-v0")
    ap.add_argument("--source", required=True)
    ap.add_argument("--calibration-source", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--alpha", type=float, default=.10)
    ap.add_argument("--methods", nargs="+", choices=METHODS,
                    default=["constant_no_residual", "global_mlp", "local_knn", "weighted_shift", "kmm_cp", "ensemble", "sift"])
    ap.add_argument("--reference", default="global_mlp")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed-base", type=int, default=8_000_000)
    args = ap.parse_args()
    if os.path.exists(args.out):
        ap.error("output already exists; choose a new immutable --out")
    os.makedirs(args.out)
    jobs = [(args.task, args.source, args.calibration_source, seed, args.alpha, args.methods,
             args.reference, args.episodes, args.seed_base) for seed in args.seeds]
    with Pool(args.workers) as pool:
        rows = [row for result in pool.starmap(one, jobs) for row in result]
    d = pd.DataFrame(rows).sort_values(["method", "seed"])
    d.to_csv(os.path.join(args.out, "per_seed.csv"), index=False)
    (d.groupby("method", as_index=False)
      .mean(numeric_only=True).to_csv(os.path.join(args.out, "summary.csv"), index=False))
    with open(os.path.join(args.out, "protocol.json"), "w") as f:
        json.dump(vars(args) | {"design": "shared_state_common_candidate_certificate_audit",
                                "limitation": "reference method alone closes the trajectory"}, f, indent=2)
    print(f"wrote {len(d)} method-by-seed audit rows to {args.out}")


if __name__ == "__main__":
    main()
