"""Pre-specified Safety-Gymnasium analysis with paired seed comparisons and Holm correction.

The report presents cost, return, and intervention together, so a collision reduction cannot be
presented without its utility/conservatism trade-off.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel


def paired(a, b, metric, rng):
    m = a[["seed", metric]].merge(b[["seed", metric]], on="seed", suffixes=("_a", "_b")).dropna()
    if len(m) < 2:
        return None
    d = m[f"{metric}_a"].to_numpy() - m[f"{metric}_b"].to_numpy()
    boots = np.array([rng.choice(d, len(d), replace=True).mean() for _ in range(10_000)])
    return dict(n=len(d), mean_A=m[f"{metric}_a"].mean(), mean_B=m[f"{metric}_b"].mean(),
                diff=d.mean(), ci95_lo=np.percentile(boots, 2.5), ci95_hi=np.percentile(boots, 97.5),
                p=ttest_rel(m[f"{metric}_a"], m[f"{metric}_b"]).pvalue if np.std(d) else np.nan)


def holm(df):
    order, running, total = df["p"].fillna(1).sort_values().index, 0.0, len(df)
    for rank, i in enumerate(order):
        p = df.loc[i, "p"] if pd.notna(df.loc[i, "p"]) else 1.0
        running = max(running, min(1.0, (total - rank) * p))
        df.loc[i, "p_holm"] = running
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/e7b", help="predictive-filter result directory")
    args = ap.parse_args()
    rows = []
    for d in sorted(glob.glob(os.path.join(args.dir, "runs", "*", "*", "seed*"))):
        task, method, seed = d.split(os.sep)[-3], d.split(os.sep)[-2], int(d.split(os.sep)[-1][4:])
        ev, tr = pd.read_csv(os.path.join(d, "eval.csv")), pd.read_csv(os.path.join(d, "train.csv"))
        meta_path = os.path.join(d, "run_metadata.json")
        meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
        last = ev.tail(2)
        rows.append(dict(task=task, method=method, seed=seed, final_return=last["ret"].mean(),
                         final_cost=last["cost"].mean(), train_cost=tr["cost"].sum(),
                         train_return_last20=tr["ret"].tail(20).mean(),
                         intervention_frac=tr["intervention_frac"].mean(),
                         uncertified_frac=tr["uncertified_frac"].mean(), q1_final=tr["q1"].iloc[-1],
                         qN_final=tr["qN"].iloc[-1], decisions=meta.get("decisions", np.nan),
                         simulator_steps=meta.get("simulator_steps", np.nan), wall_seconds=meta.get("wall_seconds", np.nan)))
    ps = pd.DataFrame(rows)
    if ps.empty:
        raise SystemExit(f"No completed Safety-Gymnasium runs under {args.dir}/runs")
    ps.to_csv(os.path.join(args.dir, "e7b_per_seed.csv"), index=False)
    ps.groupby(["task", "method"]).mean(numeric_only=True).drop(columns="seed").to_csv(os.path.join(args.dir, "e7b_summary.csv"))
    rng, comps = np.random.default_rng(0), []
    comparisons = [("psf_fixed", "sac"), ("psf", "sac"), ("psf_cl", "sac"), ("psf", "psf_fixed"),
                   ("psf_cl", "psf_fixed")]
    for task, t in ps.groupby("task"):
        for A, B in comparisons:
            for metric in ("final_cost", "final_return", "intervention_frac", "uncertified_frac"):
                r = paired(t[t.method == A], t[t.method == B], metric, rng)
                if r is not None:
                    comps.append(dict(task=task, A=A, B=B, metric=metric, **r))
    out = holm(pd.DataFrame(comps))
    out.to_csv(os.path.join(args.dir, "e7b_comparisons.csv"), index=False)
    with pd.option_context("display.width", 240, "display.float_format", "{:.3f}".format):
        print(ps.groupby(["task", "method"])[["final_cost", "final_return", "intervention_frac"]].mean().to_string())


if __name__ == "__main__":
    main()
