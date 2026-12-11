"""Summarise the frozen-policy Safety-Gymnasium closed-loop frontier.

Produces per-method confidence intervals and paired seed-level effects.  It does
not calculate MRR or nDCG: methods are continuous-control safety filters, so
return, cost, intervention, coverage, and interval width are the meaningful
axes.  ``sift_nosupport`` is excluded from inferential comparisons because it
is deliberately implementation-equivalent to ``global_mlp``.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel


METRICS = ("return_mean", "cost_mean", "cost_episode_rate", "intervention_rate",
           "uncertified_rate", "rejected_coverage", "rejected_collision_rate",
           "executed_coverage", "mean_interval_width", "wall_seconds", "simulator_steps")


def ci(x, rng, n_boot):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return np.nan, np.nan, np.nan
    boot = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1)
    return x.mean(), *np.percentile(boot, [2.5, 97.5])


def holm(p):
    out = np.full(len(p), np.nan)
    valid = [i for i, x in enumerate(p) if np.isfinite(x)]
    running = 0.0
    for rank, i in enumerate(sorted(valid, key=lambda j: p[j])):
        running = max(running, min(1.0, (len(valid) - rank) * p[i]))
        out[i] = running
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--reference", default="global_mlp")
    ap.add_argument("--boot", type=int, default=10_000)
    args = ap.parse_args()
    p = os.path.join(args.dir, "per_seed.csv")
    d = pd.read_csv(p)
    if args.reference not in set(d.method):
        ap.error(f"reference {args.reference!r} is absent from {p}")
    rng, rows = np.random.default_rng(0), []
    for (method, alpha), g in d.groupby(["method", "alpha"], sort=True):
        for metric in METRICS:
            mean, lo, hi = ci(g[metric], rng, args.boot)
            rows.append(dict(method=method, alpha=alpha, nominal_coverage=1 - alpha,
                             metric=metric, n_seeds=g.seed.nunique(), mean=mean,
                             ci95_lo=lo, ci95_hi=hi))
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(args.dir, "summary.csv"), index=False)

    pairs = []
    inferential = d[d.method != "sift_nosupport"]
    for alpha, group in inferential.groupby("alpha"):
        ref = group[group.method == args.reference]
        for method, cur in group.groupby("method"):
            if method == args.reference:
                continue
            for metric in METRICS:
                z = cur[["seed", metric]].merge(ref[["seed", metric]], on="seed", suffixes=("_method", "_ref"))
                z = z.dropna()
                if len(z) < 2:
                    continue
                diff = z[f"{metric}_method"].to_numpy() - z[f"{metric}_ref"].to_numpy()
                mean, lo, hi = ci(diff, rng, args.boot)
                pval = ttest_rel(z[f"{metric}_method"], z[f"{metric}_ref"]).pvalue if np.std(diff) else np.nan
                pairs.append(dict(method=method, reference=args.reference, alpha=alpha,
                                  nominal_coverage=1 - alpha, metric=metric, n_pairs=len(z),
                                  paired_effect=mean, ci95_lo=lo, ci95_hi=hi, p=pval))
    comparisons = pd.DataFrame(pairs)
    if len(comparisons):
        comparisons["p_holm"] = np.nan
        for alpha, idx in comparisons.groupby("alpha").groups.items():
            comparisons.loc[idx, "p_holm"] = holm(comparisons.loc[idx, "p"].to_numpy())
    comparisons.to_csv(os.path.join(args.dir, "paired_comparisons.csv"), index=False)

    # A readable safety--utility frontier: lower cost and intervention, higher return.
    fig, ax = plt.subplots(figsize=(7, 5))
    for (method, alpha), g in d.groupby(["method", "alpha"], sort=True):
        if method == "sift_nosupport":
            continue
        ax.scatter(g.cost_mean.mean(), g.return_mean.mean(), label=f"{method}, {1-alpha:.0%}")
    ax.set_xlabel("Evaluation cost per episode (lower is safer)")
    ax.set_ylabel("Evaluation return per episode (higher is better)")
    ax.set_title("Frozen-policy closed-loop safety--return frontier")
    ax.grid(alpha=.25)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(args.dir, "safety_return_frontier.png"), dpi=160)

    # Coverage cannot be interpreted without the margin paid for it.  This plot deliberately
    # contains no safety-causality claim: each closed-loop method may encounter a different
    # intervention set.  It makes the width/coverage trade-off visible instead of allowing a
    # method to win merely by widening its interval.
    fig, ax = plt.subplots(figsize=(7, 5))
    for (method, alpha), g in d.groupby(["method", "alpha"], sort=True):
        if method == "sift_nosupport":
            continue
        ax.scatter(g.mean_interval_width.mean(), g.rejected_coverage.mean(),
                   label=f"{method}, {1-alpha:.0%}")
    ax.set_xlabel("Mean proposed-action interval width")
    ax.set_ylabel("Rejected-action coverage")
    ax.set_title("Frozen-policy coverage--width frontier")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=.25)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(args.dir, "coverage_width_frontier.png"), dpi=160)

    # The per-method number of counterfactual rejected actions is a necessary disclosure:
    # it reveals that closed-loop rejected sets are endogenous, rather than common candidates.
    controls = (d.groupby(["method", "alpha"], as_index=False)
                  .agg(n_seeds=("seed", "nunique"),
                       rejected_actions_mean=("rejected_n", "mean"),
                       rejected_actions_min=("rejected_n", "min"),
                       rejected_actions_max=("rejected_n", "max"),
                       mean_width=("mean_interval_width", "mean"),
                       rejected_coverage=("rejected_coverage", "mean"),
                       intervention_rate=("intervention_rate", "mean")))
    controls["nominal_coverage"] = 1 - controls["alpha"]
    controls.to_csv(os.path.join(args.dir, "coverage_control_table.csv"), index=False)
    print("wrote summary.csv, paired_comparisons.csv, safety_return_frontier.png, "
          "coverage_width_frontier.png, and coverage_control_table.csv to " + args.dir)


if __name__ == "__main__":
    main()
