"""Paired seed-level analysis for ``sg_online_counterfactual_query`` outputs."""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel


METRICS = ("rejected_coverage", "executed_coverage", "false_certificate_rate", "cost_mean",
           "cost_episode_rate", "return_mean", "intervention_rate", "mean_interval_width",
           "clone_query_selected", "wall_seconds")


def interval(x, rng, draws):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    boot = x[rng.integers(0, len(x), (draws, len(x)))].mean(1)
    return float(x.mean()), *map(float, np.percentile(boot, [2.5, 97.5]))


def holm(p):
    answer, running = np.full(len(p), np.nan), 0.0
    valid = [i for i, v in enumerate(p) if np.isfinite(v)]
    for rank, i in enumerate(sorted(valid, key=lambda j: p[j])):
        running = max(running, min(1.0, (len(valid) - rank) * p[i]))
        answer[i] = running
    return answer


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--reference", default="executed_global")
    ap.add_argument("--boot", type=int, default=10_000)
    args = ap.parse_args()
    data = pd.read_csv(os.path.join(args.dir, "per_seed.csv"))
    if args.reference not in set(data.method):
        ap.error(f"reference {args.reference!r} missing")
    rng, summary, tests = np.random.default_rng(0), [], []
    for method, group in data.groupby("method", sort=True):
        for metric in METRICS:
            mean, lo, hi = interval(group[metric], rng, args.boot)
            summary.append(dict(method=method, metric=metric, n_seeds=group.seed.nunique(),
                                mean=mean, ci95_lo=lo, ci95_hi=hi))
    ref = data[data.method == args.reference]
    for method, group in data.groupby("method", sort=True):
        if method == args.reference:
            continue
        for metric in METRICS:
            pair = group[["seed", metric]].merge(ref[["seed", metric]], on="seed", suffixes=("_method", "_reference")).dropna()
            if len(pair) < 2:
                continue
            difference = pair[f"{metric}_method"] - pair[f"{metric}_reference"]
            mean, lo, hi = interval(difference, rng, args.boot)
            tests.append(dict(method=method, reference=args.reference, metric=metric, n_pairs=len(pair),
                              paired_effect=mean, ci95_lo=lo, ci95_hi=hi,
                              p=float(ttest_rel(pair[f"{metric}_method"], pair[f"{metric}_reference"]).pvalue)))
    tests = pd.DataFrame(tests)
    if len(tests):
        tests["p_holm"] = holm(tests.p.to_numpy())
    pd.DataFrame(summary).to_csv(os.path.join(args.dir, "summary.csv"), index=False)
    tests.to_csv(os.path.join(args.dir, "paired_comparisons.csv"), index=False)
    print("wrote summary.csv and paired_comparisons.csv to " + args.dir)


if __name__ == "__main__":
    main()
