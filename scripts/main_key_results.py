"""Main study (10 seeds): test the pre-stated claims, with Holm correction across them.

Each claim compares per-seed values of two methods: bootstrap 95% CI of the difference of means,
Welch t-test p-value, and Holm-adjusted p-value over all claims in this file.
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

R = "results/main"


def per_seed(env):
    return pd.read_csv(f"{R}/main_{env}_per_seed.csv")


def cf(env):
    return pd.read_csv(f"{R}/counterfactual_{env}/summary.csv")


def stress(env, scale):
    s = pd.read_csv(f"{R}/main_{env}_stress.csv")
    return s[s.scale == scale]


def shift(env, scale):
    s = pd.read_csv(f"{R}/main_{env}_magnitude.csv")
    return s[s.scale == scale]


def vals(df, method, col):
    return df[df.method == method].sort_values("seed")[col].dropna().to_numpy(dtype=float)


CLAIMS = [
    # (claim id, description, env, source, metric, method A, method B, expected sign of A - B)
    ("A3a", "contraction: fewer unnecessary interventions than fixed", "nominal", "cf", "unnecessary_by_clone", "adaptive", "fixed", -1),
    ("A3b", "contraction: rejected actions more often truly unsafe than fixed", "nominal", "cf", "rejected_would_collide", "adaptive", "fixed", +1),
    ("A4a", "contraction: better sample efficiency (return AUC) than fixed", "nominal", "ps", "return_auc", "adaptive", "fixed", +1),
    ("A4b", "contraction: higher final success than fixed", "nominal", "ps", "final_success", "adaptive", "fixed", +1),
    ("B6", "ARCS: higher final success than fixed", "nominal", "ps", "final_success", "arcs", "fixed", +1),
    ("C1", "gain: contraction filter under-covers rejected vs executed actions", "gain", "cfgap", None, "adaptive", None, +1),
    ("C1b", "gain: learned residual (no support) raises rejected coverage vs contraction", "gain", "cf", "rejected_residual_coverage", "sift_nosupport", "adaptive", +1),
    ("C2a", "gain: support term raises rejected coverage", "gain", "cf", "rejected_residual_coverage", "sift", "sift_nosupport", +1),
    ("C2b", "nominal: support term raises rejected coverage", "nominal", "cf", "rejected_residual_coverage", "sift", "sift_nosupport", +1),
    ("C2c", "gain: support term lowers collisions at 3x disturbance", "gain", "st3", "collision_rate", "sift", "sift_nosupport", -1),
    ("E3a", "gain: learned residual lowers collisions at 3x disturbance vs contraction", "gain", "st3", "collision_rate", "sift_nosupport", "adaptive", -1),
    ("E3b", "gain: SIFT lowers collisions at 3x disturbance vs contraction", "gain", "st3", "collision_rate", "sift", "adaptive", -1),
    ("E3c", "gain: SIFT costs success vs contraction (nominal disturbance)", "gain", "ps", "final_success", "sift", "adaptive", -1),
    ("B8", "ARCS lowers post-shift collisions vs contraction (magnitude 2x)", "nominal", "sh2", "post_shift_collision_rate", "arcs", "adaptive", -1),
]


def main():
    rng = np.random.default_rng(0)
    rows = []
    for cid, desc, env, src, metric, ma, mb, sign in CLAIMS:
        if src == "cfgap":
            d = cf(env)
            d = d[d.method == ma].sort_values("seed")
            a = (d["executed_residual_coverage"] - d["rejected_residual_coverage"]).to_numpy()
            b = np.zeros_like(a)
            ma, mb, metric = f"{ma} (executed)", f"{ma} (rejected)", "coverage gap"
        else:
            df = {"cf": lambda: cf(env), "ps": lambda: per_seed(env), "st3": lambda: stress(env, 3.0),
                  "sh2": lambda: shift(env, 2.0)}[src]()
            a, b = vals(df, ma, metric), vals(df, mb, metric)
        boots = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(10_000)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        p = ttest_ind(a, b, equal_var=False).pvalue if np.std(np.r_[a, b]) > 0 else np.nan
        diff = a.mean() - b.mean()
        rows.append(dict(claim=cid, description=desc, env=env, metric=metric, A=ma, B=mb, n=f"{len(a)} vs {len(b)}",
                         mean_A=a.mean(), mean_B=b.mean(), diff=diff, ci95_lo=lo, ci95_hi=hi, p=p,
                         expected_direction="A<B" if sign < 0 else "A>B", direction_ok=np.sign(diff) == sign))
    df = pd.DataFrame(rows)
    # Holm step-down over all claims
    order = df["p"].fillna(1.0).sort_values().index
    m, running = len(df), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * (df.loc[i, "p"] if pd.notna(df.loc[i, "p"]) else 1.0)))
        df.loc[i, "p_holm"] = running
    df["supported"] = df["direction_ok"] & (df["p_holm"] < 0.05)
    df.to_csv(f"{R}/key_results.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 70, "display.float_format", "{:.3f}".format):
        print(df[["claim", "description", "mean_A", "mean_B", "diff", "ci95_lo", "ci95_hi", "p", "p_holm", "supported"]]
              .to_string(index=False))


if __name__ == "__main__":
    main()
