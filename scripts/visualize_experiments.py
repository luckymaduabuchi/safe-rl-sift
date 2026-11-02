"""Discover project artifacts and create truthful static plots for any CSV-based experiment.

This complements policy replay: calibration, statistical tests, and baseline logs are data
analyses, not one robot trajectory, so their appropriate visualization is a plot/table.
"""
import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def artifact_kind(path):
    p = Path(path)
    if p.name == "model.pt" and (p.parent / "config.json").exists():
        return "point-robot replay: python -m scripts.view_run " + str(p.parent)
    if p.name == "model.pt" and (p.parent / "run_metadata.json").exists():
        return "Safety-Gymnasium 3-D replay: python -m scripts.view_sg_run " + str(p.parent)
    if p.name == "progress.csv":
        return "OmniSafe learning log: plot with --results " + str(p)
    return "data table: plot with --results " + str(p)


def list_artifacts(roots):
    seen = set()
    for root in roots:
        if not os.path.exists(root):
            continue
        for name in ("model.pt", "progress.csv", "summary.csv", "gaps_per_seed.csv", "eval.csv"):
            for path in Path(root).rglob(name):
                key = str(path)
                if key not in seen:
                    print(f"{key}\n  {artifact_kind(path)}")
                    seen.add(key)


def plot_csv(path, out):
    df = pd.read_csv(path)
    numeric = list(df.select_dtypes(include="number").columns)
    x = next((c for c in ("step", "TotalEnvSteps", "epoch") if c in numeric), None)
    ys = [c for c in numeric if c != x][:12]
    if not ys:
        print(f"skip {path}: no numeric columns")
        return
    ncol, nrow = 3, (len(ys) + 2) // 3
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.5 * ncol, 3 * nrow), squeeze=False)
    xv = df[x] if x else df.index
    for ax, col in zip(axes.flat, ys):
        ax.plot(xv, df[col], lw=1.5)
        ax.set_title(col)
        ax.set_xlabel(x or "row")
        ax.grid(alpha=.25)
    for ax in axes.flat[len(ys):]:
        ax.remove()
    fig.suptitle(Path(path).name + " — " + str(Path(path).parent), fontsize=10)
    fig.tight_layout()
    os.makedirs(out, exist_ok=True)
    name = str(Path(path).with_suffix("")).replace(os.sep, "__").replace(" ", "_") + ".png"
    target = os.path.join(out, name)
    fig.savefig(target, dpi=150)
    plt.close(fig)
    print("wrote", target)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="list replayable models and plottable tables")
    ap.add_argument("--roots", nargs="+", default=["runs", "results"])
    ap.add_argument("--results", help="one CSV file or directory of CSV files to plot")
    ap.add_argument("--out", default="results/visualizations")
    args = ap.parse_args()
    if args.list:
        list_artifacts(args.roots)
    if args.results:
        source = Path(args.results)
        files = [source] if source.is_file() else sorted(source.rglob("*.csv"))
        for path in files:
            plot_csv(path, args.out)
    if not args.list and not args.results:
        ap.error("use --list and/or --results")


if __name__ == "__main__":
    main()
