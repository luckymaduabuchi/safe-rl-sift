"""Paired, Holm-corrected statistics for executed-versus-rejected calibration gaps.

Works on either E1's ``e1_gaps_per_seed.csv`` or Safety-Gymnasium calibration's
``gaps_per_seed.csv``.  It keeps task/environment cells separate and writes the exact per-cell
tests used in a paper table; it never treats transitions or different tasks as replicates.
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp, ttest_rel


def add_holm(df):
    if df.empty:
        return df
    running, order = 0.0, df["p"].fillna(1).sort_values().index
    for rank, i in enumerate(order):
        p = df.loc[i, "p"] if pd.notna(df.loc[i, "p"]) else 1.0
        running = max(running, min(1.0, (len(df) - rank) * p))
        df.loc[i, "p_holm"] = running
    return df


def boot(x, rng):
    return np.percentile([rng.choice(x, len(x), replace=True).mean() for _ in range(10_000)], [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--group", nargs="+", required=True, help="columns defining one experimental cell")
    args = ap.parse_args()
    d = pd.read_csv(args.input)
    needed = {"seed", "gap", "coverage_executed", "coverage_rejected", *args.group}
    missing = needed - set(d)
    if missing:
        raise SystemExit(f"Missing columns: {sorted(missing)}")
    rng, tests = np.random.default_rng(0), []
    for key, g in d.groupby(args.group):
        x = g["gap"].dropna().to_numpy()
        if len(x) < 2:
            continue
        lo, hi = boot(x, rng)
        row = dict(zip(args.group, key if isinstance(key, tuple) else (key,)), n=len(x), mean_gap=x.mean(),
                   ci95_lo=lo, ci95_hi=hi, p=ttest_1samp(x, 0).pvalue if np.std(x) else np.nan)
        tests.append(row)
    gap_tests = add_holm(pd.DataFrame(tests))
    gap_tests.to_csv(os.path.join(args.out, f"{args.prefix}_gap_tests.csv"), index=False)

    # Support-removal ablation.  The naming differs between E1 and E1-SG but the paired seed
    # comparison is identical: support-aware rejected coverage minus global rejected coverage.
    bounds = set(d["bound"].astype(str)) if "bound" in d else set()
    pair = ("support", "global") if {"support", "global"} <= bounds else ("mlp_support", "mlp_global")
    support = []
    if set(pair) <= bounds:
        keys = [c for c in args.group if c != "bound"] + ["seed"]
        a = d[d.bound.astype(str) == pair[0]][keys + ["coverage_rejected"]]
        b = d[d.bound.astype(str) == pair[1]][keys + ["coverage_rejected"]]
        z = a.merge(b, on=keys, suffixes=("_support", "_global")).dropna()
        group_keys = [c for c in keys if c != "seed"]
        for key, g in z.groupby(group_keys):
            diff = g["coverage_rejected_support"].to_numpy() - g["coverage_rejected_global"].to_numpy()
            if len(diff) < 2:
                continue
            lo, hi = boot(diff, rng)
            support.append(dict(zip(group_keys, key if isinstance(key, tuple) else (key,)), n=len(diff),
                                mean_improvement=diff.mean(), ci95_lo=lo, ci95_hi=hi,
                                p=ttest_rel(g["coverage_rejected_support"], g["coverage_rejected_global"]).pvalue
                                if np.std(diff) else np.nan))
    add_holm(pd.DataFrame(support)).to_csv(os.path.join(args.out, f"{args.prefix}_support_repair_tests.csv"), index=False)


if __name__ == "__main__":
    main()
