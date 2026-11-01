"""Learning curves and summary table (Section 5 metrics) across methods and seeds."""
import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LABELS = {"sac": "SAC", "sac_lag": "SAC-Lagrangian", "fixed": "SAC + fixed-margin filter",
          "adaptive": "SAC + contraction filter", "arcs": "SAC + ARCS", "arcs_nocontraction": "ARCS w/o contraction",
          "arcs_nofallback": "ARCS w/o fallback", "adaptive_nocontraction": "abl: observer, no contraction",
          "adaptive_empirical": "abl: comp. + empirical margin",
          "empirical": "abl: empirical margin", "nominal": "abl: zero margin",
          "sift": "SAC + SIFT", "sift_nosupport": "SIFT w/o support term", "arcs2": "SAC + ARCS v2 (decay)", "arcs_sift": "SAC + ARCS-SIFT (ACI)",
          "ens_shield": "SAC + ensemble shield"}
ORDER = list(LABELS)


def load(root, name):
    frames = []
    for path in glob.glob(os.path.join(root, "*", "seed*", name)):
        df = pd.read_csv(path)
        df["method"] = path.split(os.sep)[-3]
        df["seed"] = int(path.split(os.sep)[-2][4:])
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def steps_to_threshold(ev, col, thr):
    hit = ev[ev[col] >= thr]
    return hit["step"].min() if len(hit) else np.nan


def plot_curves(ev, tr, out):
    methods = [m for m in ORDER if m in set(ev["method"])]
    panels = [("eval", "return", "Eval return"), ("eval", "success_rate", "Eval success rate"),
              ("eval", "collision_rate", "Eval collision rate"), ("train", "cum_cost", "Training cumulative cost"),
              ("eval", "intervention_frac", "Filter intervention fraction"), ("train", "return", "Training episode return")]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, (src, col, title) in zip(axes.ravel(), panels):
        for m in methods:
            if src == "eval":
                d = ev[ev.method == m].groupby(["seed", "step"])[col].mean().unstack(0)
            else:
                d = tr[tr.method == m]
                grid = np.linspace(d["step"].min(), d["step"].max(), 100)
                d = pd.DataFrame({s: np.interp(grid, g["step"], g[col].rolling(20, min_periods=1).mean()
                                               if col == "return" else g[col])
                                  for s, g in d.groupby("seed")}, index=grid)
            mu, sd = d.mean(axis=1), d.std(axis=1).fillna(0)
            ax.plot(d.index, mu, label=LABELS[m])
            ax.fill_between(d.index, mu - sd, mu + sd, alpha=0.15)
        ax.set_title(title)
        ax.set_xlabel("environment steps")
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")


def summary_table(ev, tr, return_thr):
    rows = []
    for m in [m for m in ORDER if m in set(ev["method"])]:
        e, t = ev[ev.method == m], tr[tr.method == m]
        final = e[e.step == e.groupby("seed")["step"].transform("max")]
        per_seed_cost = t.groupby("seed")["cost"].sum()
        per_seed_coll = (t["cost"] > 0).groupby(t["seed"]).sum()
        stt = [steps_to_threshold(g, "return", return_thr) for _, g in e.groupby("seed")]
        f = lambda s: f"{s.mean():.3g} ± {s.std():.2g}"
        rows.append({
            "method": LABELS[m], "seeds": final["seed"].nunique(),
            "final return": f(final["return"]), "final success": f(final["success_rate"]),
            "final collision rate": f(final["collision_rate"]),
            "train cost (total)": f(per_seed_cost), "train collision episodes": f(per_seed_coll),
            "train worst violation": f"{t['max_violation'].max():.3g}",
            f"steps to return {return_thr:g}": f"{np.nanmean(stt):.0f} ({np.sum(~np.isnan(stt))}/{len(stt)} hit)"
            if not np.all(np.isnan(stt)) else "not reached",
            "train interv. frac": f(t.groupby("seed")["intervention_frac"].mean()),
            "interv. size": f(t.groupby("seed")["intervention_size"].mean()),
            "solver fail steps": int(t["filter_fail"].sum()),
            "filter ms/step": f"{t['filter_ms_per_step'].mean():.3f}",
        })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default="runs/pilot")
    ap.add_argument("--out", default="results")
    ap.add_argument("--return-threshold", type=float, default=15.0)
    ap.add_argument("--reference", default="fixed", help="method the others are compared against")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    ev, tr = load(args.root, "eval.csv"), load(args.root, "train.csv")
    tag = os.path.basename(os.path.normpath(args.root))
    plot_curves(ev, tr, os.path.join(args.out, f"{tag}_curves.png"))
    table = summary_table(ev, tr, args.return_threshold)
    table.to_csv(os.path.join(args.out, f"{tag}_summary.csv"), index=False)
    md = table.to_markdown(index=False) if hasattr(table, "to_markdown") else table.to_string(index=False)
    with open(os.path.join(args.out, f"{tag}_summary.md"), "w") as f:
        f.write(md + "\n")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(table.to_string(index=False))

    ps = per_seed_metrics(ev, tr, args.return_threshold)
    ps.to_csv(os.path.join(args.out, f"{tag}_per_seed.csv"), index=False)
    frontier = safety_return_frontier(ps)
    frontier.to_csv(os.path.join(args.out, f"{tag}_safety_return_frontier.csv"), index=False)
    if args.reference in set(ps.method):
        cmp = compare(ps, args.reference)
        cmp.to_csv(os.path.join(args.out, f"{tag}_vs_{args.reference}.csv"), index=False)
        with pd.option_context("display.width", 250, "display.max_rows", 500, "display.float_format", "{:.4g}".format):
            print(f"\nDifferences vs {LABELS[args.reference]} (bootstrap 95% CI, Welch t-test):")
            print(cmp.to_string(index=False))


def per_seed_metrics(ev, tr, return_thr):
    """One row per (method, seed) with the quantities compared statistically."""
    rows = []
    for (m, s), e in ev.groupby(["method", "seed"]):
        e = e.sort_values("step")
        t = tr[(tr.method == m) & (tr.seed == s)]
        steps = e["step"].to_numpy()
        row = {"method": m, "seed": s,
               # sample efficiency: normalised area under the eval-return curve
               "return_auc": np.trapz(e["return"], steps) / (steps[-1] - steps[0]),
               "steps_to_threshold": steps_to_threshold(e, "return", return_thr),
               "final_success": e["success_rate"].iloc[-1],
               "final_return": e["return"].iloc[-1],
               "final_collision_rate": e["collision_rate"].iloc[-1],
               "final_intervention_frac": e["intervention_frac"].iloc[-1],
               "train_cost": t["cost"].sum(),
               "train_collision_episodes": (t["cost"] > 0).sum(),
               "filter_fail_steps": t["filter_fail"].sum(),
               "interventions_per_step": (t["intervention_frac"] * t["length"]).sum() / t["length"].sum()}
        if "unnecessary_interventions" in t and t["unnecessary_interventions"].notna().all():
            n = t["interventions"].sum()
            row["unnecessary_frac"] = t["unnecessary_interventions"].sum() / n if n else np.nan
            row["necessary_per_step"] = (n - t["unnecessary_interventions"].sum()) / t["length"].sum()
        rows.append(row)
    return pd.DataFrame(rows)


def safety_return_frontier(ps, n_boot=10_000, seed=0):
    """One row per method for an auditable final-return versus training-safety frontier.

    This deliberately reports all methods instead of labelling a point ``best``: return, safety,
    and intervention are distinct axes and a Pareto judgement depends on the constraint budget.
    """
    rng, rows = np.random.default_rng(seed), []
    metrics = ("final_return", "return_auc", "train_cost", "train_collision_episodes",
               "final_collision_rate", "interventions_per_step", "filter_fail_steps")
    for method, g in ps.groupby("method"):
        row = {"method": method, "n_seeds": len(g)}
        for metric in metrics:
            x = g[metric].dropna().to_numpy()
            row[f"{metric}_mean"] = x.mean() if len(x) else np.nan
            if len(x):
                boot = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
                row[f"{metric}_ci95_lo"], row[f"{metric}_ci95_hi"] = np.percentile(boot, [2.5, 97.5])
        rows.append(row)
    return pd.DataFrame(rows)


def compare(ps, reference, n_boot=10_000, seed=0):
    """Paired effects versus a shared-seed reference, with bootstrap CIs and Holm correction."""
    from scipy.stats import ttest_rel
    rng = np.random.default_rng(seed)
    metrics = [c for c in ps.columns if c not in ("method", "seed")]
    ref = ps[ps.method == reference]
    rows = []
    for m in [m for m in ORDER if m in set(ps.method) and m != reference]:
        cur = ps[ps.method == m]
        for k in metrics:
            pair = cur[["seed", k]].merge(ref[["seed", k]], on="seed", suffixes=("_cur", "_ref")).dropna()
            if len(pair) < 2:
                continue
            diff = pair[f"{k}_cur"].to_numpy() - pair[f"{k}_ref"].to_numpy()
            boots = diff[rng.integers(0, len(diff), size=(n_boot, len(diff)))].mean(axis=1)
            lo, hi = np.percentile(boots, [2.5, 97.5])
            p = ttest_rel(pair[f"{k}_cur"], pair[f"{k}_ref"]).pvalue if np.std(diff) else np.nan
            rows.append({"method": LABELS[m], "vs": LABELS[reference], "metric": k, "n_pairs": len(pair),
                         "mean": pair[f"{k}_cur"].mean(), "ref_mean": pair[f"{k}_ref"].mean(),
                         "paired_diff": diff.mean(), "ci95_lo": lo, "ci95_hi": hi, "paired_t_p": p})
    out = pd.DataFrame(rows)
    if not out.empty:
        order, running = out["paired_t_p"].fillna(1).sort_values().index, 0.0
        for rank, i in enumerate(order):
            p = out.loc[i, "paired_t_p"] if pd.notna(out.loc[i, "paired_t_p"]) else 1.0
            running = max(running, min(1.0, (len(out) - rank) * p))
            out.loc[i, "p_holm"] = running
    return out


if __name__ == "__main__":
    main()
