"""Plot stress / failure-detection / calibration results written by `python -m safenav.evaluate`."""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from scripts.analyze import LABELS, ORDER

METRICS = [("success_rate", "Success rate"), ("post_or_collision", "Collision rate"),
           ("coverage", "Coverage P(residual ≤ margin)"), ("unnecessary_intervention_frac", "Unnecessary / all interventions"),
           ("detect_frac", "Shift detected (episodes)"), ("mean_latency", "Detection latency (steps)")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    df = pd.read_csv(args.csv)
    # mid-episode shifts: post-shift collision rate per step; persistent stress: episode collision rate
    df["post_or_collision"] = df["post_shift_collision_rate"].where(df["shift_step"] >= 0, df["collision_rate"])
    kinds = list(dict.fromkeys(df["kind"]))
    methods = [m for m in ORDER if m in set(df["method"])]
    fig, axes = plt.subplots(len(kinds), len(METRICS), figsize=(4 * len(METRICS), 3.2 * len(kinds)), squeeze=False)
    for i, kind in enumerate(kinds):
        d = df[df.kind == kind]
        for j, (col, title) in enumerate(METRICS):
            ax = axes[i, j]
            for m in methods:
                g = d[d.method == m].groupby("scale")[col]
                mu, sd = g.mean(), g.std().fillna(0)
                if mu.notna().any():
                    ax.errorbar(mu.index, mu.values, yerr=sd.values, marker="o", ms=3, capsize=2, label=LABELS[m])
            ax.set_title(f"{kind}: {title}", fontsize=9)
            ax.set_xlabel("shift scale")
            ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    out = args.out or os.path.splitext(args.csv)[0] + ".png"
    fig.savefig(out, dpi=120)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
