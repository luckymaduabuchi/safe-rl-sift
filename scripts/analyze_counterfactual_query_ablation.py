"""Seed-level summary and pre-specified contrasts for oracle-query ablations.

The input is produced by ``sg_counterfactual_query_ablation``.  A transition is
never treated as an independent replicate: effects and confidence intervals are
paired over seeds.  This script does not reinterpret the oracle as a deployable
method or as an online policy-training result.
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel


def bootstrap(x, rng, draws=10_000):
    x = np.asarray(x, float)
    samples = x[rng.integers(0, len(x), (draws, len(x)))].mean(1)
    return float(x.mean()), *map(float, np.percentile(samples, [2.5, 97.5]))


def holm(values):
    adjusted = np.full(len(values), np.nan)
    valid = [i for i, value in enumerate(values) if np.isfinite(value)]
    running = 0.0
    for rank, i in enumerate(sorted(valid, key=lambda j: values[j])):
        running = max(running, min(1.0, (len(valid) - rank) * values[i]))
        adjusted[i] = running
    return adjusted


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--boot", type=int, default=10_000)
    args = ap.parse_args()
    data = pd.read_csv(os.path.join(args.dir, "per_seed.csv"))
    required = {"query_fraction", "bound", "set", "seed", "coverage", "mean_width", "mean_error"}
    if missing := required - set(data):
        ap.error("missing columns: " + ", ".join(sorted(missing)))
    rng, summary_rows, effects = np.random.default_rng(0), [], []
    for keys, group in data.groupby(["query_fraction", "bound", "set"], sort=True):
        for metric in ("coverage", "mean_width", "mean_error", "queried_rejected_n"):
            mean, lo, hi = bootstrap(group[metric], rng, args.boot)
            summary_rows.append(dict(query_fraction=keys[0], bound=keys[1], set=keys[2],
                                     metric=metric, n_seeds=group.seed.nunique(), mean=mean,
                                     ci95_lo=lo, ci95_hi=hi))
    # Pre-specified, interpretable contrast: adding privileged rejected labels
    # versus no privileged labels, within the same uncertainty rule and test set.
    baseline = data[data.query_fraction == 0]
    for (fraction, bound, set_name), group in data[data.query_fraction > 0].groupby(
            ["query_fraction", "bound", "set"], sort=True):
        ref = baseline[(baseline.bound == bound) & (baseline.set == set_name)]
        for metric in ("coverage", "mean_width", "mean_error"):
            paired = group[["seed", metric]].merge(ref[["seed", metric]], on="seed", suffixes=("_query", "_zero"))
            delta = paired[f"{metric}_query"] - paired[f"{metric}_zero"]
            if len(delta) < 2:
                continue
            mean, lo, hi = bootstrap(delta, rng, args.boot)
            effects.append(dict(query_fraction=fraction, bound=bound, set=set_name, metric=metric,
                                n_pairs=len(delta), paired_effect=mean, ci95_lo=lo, ci95_hi=hi,
                                p=float(ttest_rel(paired[f"{metric}_query"], paired[f"{metric}_zero"]).pvalue)))
    effects = pd.DataFrame(effects)
    if len(effects):
        # One family across all queried fractions, bounds, sets and reported
        # metrics; this conservative correction is simple to audit.
        effects["p_holm"] = holm(effects.p.to_numpy())
    pd.DataFrame(summary_rows).to_csv(os.path.join(args.dir, "summary_with_ci.csv"), index=False)
    effects.to_csv(os.path.join(args.dir, "paired_query_effects.csv"), index=False)
    print("wrote summary_with_ci.csv and paired_query_effects.csv to " + args.dir)


if __name__ == "__main__":
    main()
