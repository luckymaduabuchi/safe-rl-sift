"""Recompute an E1 calibration-width frontier from frozen raw trajectories.

The frontier varies nominal coverage without using rejected outcomes for fitting,
then reports rejected-action coverage, interval width, intervention rate, and
the clone-measured collision rate of rejected actions.  It is an *offline
calibration* frontier: return and closed-loop collision effects require a
separate deployment sweep and are deliberately not inferred from these rows.
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.shield_calibration import analyse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/e1")
    ap.add_argument("--raw-source", default=None,
                    help="directory containing raw/*.npz; defaults to --dir")
    ap.add_argument("--coverages", type=float, nargs="+", default=[0.80, 0.85, 0.90, 0.95])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or os.path.join(args.dir, "calibration_frontier")
    os.makedirs(out, exist_ok=True)
    rows = []
    raw_source = args.raw_source or args.dir
    for path in sorted(glob.glob(os.path.join(raw_source, "raw", "*.npz"))):
        tag = os.path.basename(path)[:-4]
        env, shield = tag.split("_lam")[0], tag.split("_lam")[1].split("_s")[0]
        seed = int(tag.rsplit("_s", 1)[1])
        raw = np.load(path)
        train = {k[6:]: raw[k] for k in raw.files if k.startswith("train_")}
        test = {k[5:]: raw[k] for k in raw.files if k.startswith("test_")}
        for coverage in args.coverages:
            for r in analyse(train, test, seed, alpha=1 - coverage):
                if r["set"] != "rejected" or r["support_bin"] != "all":
                    continue
                mask = test["intervened"]
                rows.append(dict(env=env, shield=shield, seed=seed, nominal_coverage=coverage,
                                 method=f"{r['model']}/{r['bound']}", rejected_coverage=r["coverage"],
                                 mean_width=r["mean_width"], intervention_rate=float(mask.mean()),
                                 rejected_clone_collision=float(test["cf_cost"][mask].mean()) if mask.any() else np.nan,
                                 infinite_width_frac=r["infinite_width_frac"]))
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(out, "per_seed.csv"), index=False)
    summary = d.groupby(["env", "shield", "method", "nominal_coverage"]).agg(
        n=("seed", "nunique"), rejected_coverage=("rejected_coverage", "mean"),
        mean_width=("mean_width", "mean"), intervention_rate=("intervention_rate", "mean"),
        rejected_clone_collision=("rejected_clone_collision", "mean"),
        infinite_width_frac=("infinite_width_frac", "mean")).reset_index()
    summary.to_csv(os.path.join(out, "summary.csv"), index=False)
    for (env, shield), g in summary.groupby(["env", "shield"]):
        fig, ax = plt.subplots(figsize=(6, 4))
        for method, h in g.groupby("method"):
            ax.plot(h.mean_width, h.rejected_coverage, marker="o", label=method)
        ax.set(xlabel="mean rejected-action interval width", ylabel="rejected-action coverage",
               title=f"Offline calibration frontier: {env}, shield {shield}")
        ax.grid(alpha=.3); ax.legend(fontsize=7); fig.tight_layout()
        fig.savefig(os.path.join(out, f"{env}_shield{shield}.png"), dpi=150); plt.close(fig)
    print(f"Wrote {out}. This is not a closed-loop return/collision frontier.")


if __name__ == "__main__":
    main()
