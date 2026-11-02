"""E4: recoverability.  Narrow passages, dead ends and obstacles pressed against walls stress the
filters' feasibility and backup behaviour.  Separates *safety* failures (collisions, infeasible
QPs, uncertified backups) from *liveness* failures (getting stuck without collision).

Policies: an obstacle-ignoring goal seeker, uniform-random actions, and trained unfiltered SAC
policies (runs/main_nominal/sac, deterministic) so that only the filter varies.
Writes results/e4/e4.csv and a console table.
"""
import argparse
import os
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

from safenav.env import EnvConfig, PointNavEnv
from safenav.evaluate import load_run
from safenav.filters import make_filter
from safenav.wrappers import SafetyFilterWrapper
from safenav.live import show_point_episode

LAYOUTS = ["passage", "deadend", "wallhug"]
METHODS = ["nominal", "fixed", "adaptive", "adaptive_rec", "arcs", "arcs2"]


def run(layout, method, policy_name, episodes):
    torch.set_num_threads(1)
    cfg = replace(EnvConfig(), layout=layout)
    env = SafetyFilterWrapper(PointNavEnv(cfg), None)
    base = env.unwrapped
    rng = np.random.default_rng(0)
    agent = load_run(policy_name)[0] if policy_name.startswith("runs/") else None
    agg = dict(layout=layout, method=method, policy=policy_name, episodes=0, success=0, collision_eps=0,
               collision_steps=0, max_violation=0.0, steps=0, fail_steps=0, collisions_after_fail=0,
               backup_steps=0, backup_certified=0, rec_rejected=0, stuck=0, filter_ms=0.0)
    for ep in range(episodes):
        env.safety_filter = make_filter(method, EnvConfig())  # nominal assumed bounds, fresh per episode
        obs, _ = env.reset(seed=60_000 + ep)
        agg["episodes"] += 1
        failed, collided, path = False, False, [base.p.copy()]
        for _ in range(cfg.max_steps):
            if agent is not None:
                a = agent.act(obs, deterministic=True)
            elif policy_name == "goal_seeker":
                v = base.goal - base.p
                a = cfg.a_max * v / (np.linalg.norm(v) + 1e-9)
            else:
                a = rng.uniform(-cfg.a_max, cfg.a_max, 2)
            obs, _, term, trunc, info = env.step(a)
            path.append(base.p.copy())
            agg["steps"] += 1
            failed |= info["filter_fail"]
            agg["fail_steps"] += int(info["filter_fail"])
            agg["backup_steps"] += int(info["backup_used"])
            agg["backup_certified"] += int(info["backup_certified"])
            agg["rec_rejected"] += int(info.get("rec_rejected", False))
            agg["filter_ms"] += 1e3 * info["filter_time"]
            if info["cost"] > 0:
                agg["collision_steps"] += 1
                agg["collisions_after_fail"] += int(failed)
                collided = True
            agg["max_violation"] = max(agg["max_violation"], info["violation"])
            if term or trunc:
                agg["success"] += int(info["success"])
                break
        agg["collision_eps"] += int(collided)
        if not info["success"] and np.linalg.norm(path[-1] - path[max(0, len(path) - 50)]) < 0.05:
            agg["stuck"] += 1  # liveness failure: no progress over the last 50 steps
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="?", choices=["live"])
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--sac-runs", nargs="*", default=[f"runs/main_nominal/sac/seed{s}" for s in range(5)])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="results/e4")
    ap.add_argument("--live-layout", choices=LAYOUTS, default="passage")
    ap.add_argument("--live-method", choices=METHODS, default="adaptive_rec")
    ap.add_argument("--live-policy", default="goal_seeker",
                    help="goal_seeker, random, or a trained run directory such as runs/main_nominal/sac/seed0")
    ap.add_argument("--live-seed", type=int, default=60_000)
    ap.add_argument("--live-interval-ms", type=int, default=100)
    args = ap.parse_args()
    if args.mode == "live":
        cfg = replace(EnvConfig(), layout=args.live_layout)
        env = SafetyFilterWrapper(PointNavEnv(cfg), make_filter(args.live_method, EnvConfig()))
        base, rng = env.unwrapped, np.random.default_rng(0)
        if args.live_policy.startswith("runs/"):
            agent = load_run(args.live_policy)[0]
            policy = lambda obs: agent.act(obs, deterministic=True)
        elif args.live_policy == "goal_seeker":
            policy = lambda _o: cfg.a_max * (base.goal - base.p) / (np.linalg.norm(base.goal - base.p) + 1e-9)
        elif args.live_policy == "random":
            policy = lambda _o: rng.uniform(-cfg.a_max, cfg.a_max, 2)
        else:
            ap.error("--live-policy must be goal_seeker, random, or a run directory under runs/")
        show_point_episode(env, policy, args.live_seed,
                           title=f"E4 recoverability: {args.live_layout}, {args.live_method}",
                           interval_ms=args.live_interval_ms)
        return
    os.makedirs(args.out, exist_ok=True)
    policies = ["goal_seeker", "random"] + args.sac_runs
    jobs = [(l, m, p, args.episodes) for l in LAYOUTS for m in METHODS for p in policies]
    with Pool(args.workers) as pool:
        df = pd.DataFrame(pool.starmap(run, jobs))
    df["policy_kind"] = df["policy"].where(~df["policy"].str.startswith("runs/"), "trained_sac")
    df.to_csv(os.path.join(args.out, "e4.csv"), index=False)
    g = df.groupby(["layout", "policy_kind", "method"]).sum(numeric_only=True)
    t = pd.DataFrame({
        "success": g["success"] / g["episodes"], "collision_ep": g["collision_eps"] / g["episodes"],
        "stuck": g["stuck"] / g["episodes"], "infeasible_frac": g["fail_steps"] / g["steps"],
        "collisions_after_fail": g["collisions_after_fail"], "backup_steps": g["backup_steps"],
        "backup_cert_frac": g["backup_certified"] / g["backup_steps"].clip(lower=1),
        "rec_rejected": g["rec_rejected"], "ms_per_step": g["filter_ms"] / g["steps"]})
    t.to_csv(os.path.join(args.out, "e4_summary.csv"))
    with pd.option_context("display.width", 250, "display.max_rows", 300, "display.float_format", "{:.3f}".format):
        print(t.to_string())


if __name__ == "__main__":
    main()
