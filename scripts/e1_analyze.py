"""Step 4 analysis of E1: does stronger shielding increase the calibration gap?

Policy, environment and data size are fixed by design in scripts/shield_calibration.py, so the
shield strength is the only varied factor.  Per (env, model, bound, shield, seed):
    gap = coverage(executed) - coverage(rejected)
Reports mean +- sd over seeds, the slope of the gap in the shield strength (OLS on per-seed points,
bootstrap CI by resampling seeds), coverage by support bin, and a figure.
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/e1")
    args = ap.parse_args()
    df = pd.read_csv(os.path.join(args.dir, "e1_rows.csv"))
    allb = df[df.support_bin == "all"]
    w = allb.pivot_table(index=["env", "model", "bound", "shield", "seed"], columns="set",
                         values=["coverage", "mean_width", "mean_err"]).reset_index()
    w.columns = ["_".join(c).strip("_") for c in w.columns]
    w = w[w["coverage_rejected"].notna()].copy()
    w["gap"] = w["coverage_executed"] - w["coverage_rejected"]
    w["shield"] = w["shield"].astype(float)
    w.to_csv(os.path.join(args.dir, "e1_gaps_per_seed.csv"), index=False)

    agg = w.groupby(["env", "model", "bound", "shield"]).agg(
        cov_exec=("coverage_executed", "mean"), cov_rej=("coverage_rejected", "mean"),
        gap=("gap", "mean"), gap_sd=("gap", "std"), width=("mean_width_executed", "mean"),
        err_exec=("mean_err_executed", "mean"), err_rej=("mean_err_rejected", "mean"), seeds=("seed", "nunique"))
    agg.to_csv(os.path.join(args.dir, "e1_gaps.csv"))

    rng = np.random.default_rng(0)
    slopes = []
    for key, g in w.groupby(["env", "model", "bound"]):
        seeds = g["seed"].unique()
        fit = lambda d: np.polyfit(d["shield"], d["gap"], 1)[0]
        boots = []
        for _ in range(2000):
            pick = rng.choice(seeds, len(seeds))
            d = pd.concat([g[g.seed == s] for s in pick])
            if d["shield"].nunique() > 1:
                boots.append(fit(d))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        slopes.append(dict(zip(["env", "model", "bound"], key), slope_per_unit_shield=fit(g), ci95_lo=lo, ci95_hi=hi,
                           mean_gap=g["gap"].mean()))
    slopes = pd.DataFrame(slopes)
    slopes.to_csv(os.path.join(args.dir, "e1_slopes.csv"), index=False)

    bins = df[(df.support_bin != "all")].groupby(["env", "model", "bound", "shield", "set", "support_bin"]).agg(
        coverage=("coverage", "mean"), n=("n", "sum"), mean_err=("mean_err", "mean")).reset_index()
    bins.to_csv(os.path.join(args.dir, "e1_support_bins.csv"), index=False)

    envs = list(dict.fromkeys(w["env"]))
    fig, axes = plt.subplots(1, len(envs), figsize=(5 * len(envs), 3.8), squeeze=False, sharey=True)
    for ax, env in zip(axes[0], envs):
        for (model, bound), g in w[w.env == env].groupby(["model", "bound"]):
            s = g.groupby("shield")["gap"]
            ax.errorbar(s.mean().index, s.mean().values, yerr=s.std().values, marker="o", capsize=3,
                        label=f"{model} / {bound}")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_title(f"{env}: coverage(executed) - coverage(rejected)")
        ax.set_xlabel("shield margin (x w_bar)")
        ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel("calibration gap")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.dir, "e1_gap.png"), dpi=130)

    with pd.option_context("display.width", 250, "display.max_rows", 500, "display.float_format", "{:.3f}".format):
        print(agg.to_string())
        print("\nSlope of the gap in shield strength (bootstrap over seeds):")
        print(slopes.to_string(index=False))


if __name__ == "__main__":
    main()
