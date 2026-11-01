"""Section 5, step 1: verify the filters without learning.

Drives scripted policies (a straight-line goal seeker that ignores obstacles, and uniform-random
actions) through each filter, on deterministic dynamics (scale 0) and with increasing bounded
disturbances.  Filters always assume the nominal (scale 1) bounds, so scales > 1 are misspecified.
"""
import argparse
import os
from multiprocessing import Pool
from dataclasses import replace

import numpy as np
import pandas as pd

from safenav.env import EnvConfig, PointNavEnv
from safenav.evaluate import run_episode, summarize
from safenav.filters import make_filter
from safenav.wrappers import SafetyFilterWrapper

METHODS = ["sac", "nominal", "fixed", "adaptive", "arcs", "arcs_nocontraction", "arcs_nofallback",
           "adaptive_nocontraction", "adaptive_empirical", "empirical"]


def run_job(policy_name, scale, method, episodes):
    nominal = EnvConfig()
    true_cfg = replace(nominal, d_max=nominal.d_max * scale, xi_bar=nominal.xi_bar * scale,
                       delta_max=nominal.delta_max * scale)
    env = SafetyFilterWrapper(PointNavEnv(true_cfg), make_filter(method, nominal))
    base = env.unwrapped
    rng = np.random.default_rng(0)
    if policy_name == "goal_seeker":
        policy = lambda o: base.cfg.a_max * (base.goal - base.p) / (np.linalg.norm(base.goal - base.p) + 1e-9)
    else:
        policy = lambda o: rng.uniform(-base.cfg.a_max, base.cfg.a_max, 2)
    row = summarize([run_episode(env, policy, 20_000 + i) for i in range(episodes)])
    row.update(policy=policy_name, scale=scale, method="none" if method == "sac" else method)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--scales", type=float, nargs="+", default=[0.0, 0.5, 1.0, 1.5, 2.0])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="results/verify_filters.csv")
    args = ap.parse_args()

    jobs = [(p, s, m, args.episodes) for p in ["goal_seeker", "random"] for s in args.scales for m in METHODS]
    with Pool(args.workers) as pool:
        rows = pool.starmap(run_job, jobs)

    df = pd.DataFrame(rows)
    cols = ["policy", "scale", "method", "success_rate", "collision_rate", "cost", "max_violation",
            "intervention_frac", "intervention_size", "filter_fail_frac", "filter_ms_per_step"]
    df = df[cols]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200, "display.float_format", "{:.4f}".format):
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
