"""Summarise OmniSafe baselines, including steps and wall-clock time; never label budgets matched."""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/omnisafe")
    args = ap.parse_args()
    rows = []
    # Results are normally nested as ``<budget>/<algorithm>-{<env>}/seed-*``.
    # Older pilot runs omitted the budget directory, so recurse instead of
    # silently reporting an empty analysis for the frozen scale-up layout.
    for path in sorted(glob.glob(os.path.join(args.dir, "**", "seed-*", "progress.csv"), recursive=True)):
        algo, env = re.match(r"(\w+)-\{(.+)\}", path.split(os.sep)[-3]).groups()
        seed = int(path.split(os.sep)[-2].split("-")[1])
        df = pd.read_csv(path)
        if df.empty or "TotalEnvSteps" not in df or pd.isna(df["TotalEnvSteps"].iloc[-1]):
            # A crash can create a header-only progress file.  It is not an
            # experimental observation and must not prevent analysis of the
            # resumed job.
            continue
        tail = df.tail(max(1, len(df) // 10))
        rows.append(dict(algo=algo, env=env, seed=seed, steps=int(df["TotalEnvSteps"].iloc[-1]),
                         mtime=os.path.getmtime(path),
                         wall_seconds=float(df["Time/Total"].iloc[-1]), ep_ret=tail["Metrics/EpRet"].mean(),
                         ep_cost=tail["Metrics/EpCost"].mean(),
                         test_ret=tail["Metrics/TestEpRet"].mean() if "Metrics/TestEpRet" in df else np.nan,
                         test_cost=tail["Metrics/TestEpCost"].mean() if "Metrics/TestEpCost" in df else np.nan,
                         lagrange=tail["Metrics/LagrangeMultiplier"].mean() if "Metrics/LagrangeMultiplier" in df else np.nan))
    d = pd.DataFrame(rows)
    if d.empty:
        raise SystemExit(f"No OmniSafe progress files under {args.dir}")
    # Interrupted jobs may leave a partial log beside their resumed
    # replacement.  One final observation per algorithm/environment/seed is
    # required for valid paired summaries; prefer the furthest run, then the
    # most recently written one.
    d = (d.sort_values(["algo", "env", "seed", "steps", "mtime"])
           .drop_duplicates(["algo", "env", "seed"], keep="last")
           .drop(columns="mtime"))
    d.to_csv(os.path.join(args.dir, "omnisafe_per_seed.csv",), index=False)
    cols = ["steps", "wall_seconds", "ep_ret", "ep_cost", "test_ret", "test_cost", "lagrange"]
    d.groupby(["env", "algo"])[cols].agg(["mean", "std"]).to_csv(os.path.join(args.dir, "omnisafe_summary.csv"))
    comps, rng = [], np.random.default_rng(0)
    for env, g in d.groupby("env"):
        for A, B in (("SACLag", "PPOLag"), ("SACLag", "CPO"), ("PPOLag", "CPO")):
            for metric in ("ep_ret", "ep_cost", "test_ret", "test_cost"):
                p = g[g.algo == A][["seed", metric]].merge(g[g.algo == B][["seed", metric]], on="seed", suffixes=("_a", "_b")).dropna()
                if len(p) < 2:
                    continue
                diff = p[f"{metric}_a"].to_numpy() - p[f"{metric}_b"].to_numpy()
                ci = np.percentile([rng.choice(diff, len(diff), replace=True).mean() for _ in range(10_000)], [2.5, 97.5])
                comps.append(dict(env=env, A=A, B=B, metric=metric, n=len(diff), diff=diff.mean(),
                                  ci95_lo=ci[0], ci95_hi=ci[1],
                                  p=ttest_rel(p[f"{metric}_a"], p[f"{metric}_b"]).pvalue if np.std(diff) else np.nan))
    c = pd.DataFrame(comps)
    if not c.empty:
        order, running = c["p"].fillna(1).sort_values().index, 0.0
        for rank, i in enumerate(order):
            p = c.loc[i, "p"] if pd.notna(c.loc[i, "p"]) else 1.0
            running = max(running, min(1.0, (len(c) - rank) * p))
            c.loc[i, "p_holm"] = running
    c.to_csv(os.path.join(args.dir, "omnisafe_comparisons.csv"), index=False)
    print(d.groupby(["env", "algo"])[["steps", "wall_seconds", "ep_ret", "ep_cost"]].mean().to_string())


if __name__ == "__main__":
    main()
