"""Empirical check of the gap decomposition (docs/theory.md, Theorem 1a) on the saved E1 data.

For the constant-width conformal bound fitted on executed data (base predictor: causal drift observer;
constant residual model), per condition:
  selection term   c_E - c_{E|I}
  action shift     c_{E|I} - c_R
  L_hat            95th percentile of (S_r - S_e)^+ / Delta      (empirical action-Lipschitz constant)
  kappa_hat        density of S_e (intervened steps) on [q - h, q]
  bound_1a         kappa_hat * L_hat * E[Delta]                    (Theorem 1a, upper bound on the action shift)
Writes results/e1/e1_theory_check.csv.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

from scripts.shield_calibration import causal_drift, conformal_q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/e1", help="E1 result directory containing raw/*.npz")
    args = ap.parse_args()
    rows = []
    bins_rows = []
    for path in sorted(glob.glob(os.path.join(args.dir, "raw", "*.npz"))):
        tag = os.path.basename(path)[:-4]
        if "lamnone" in tag:
            continue
        env, lam, seed = tag.split("_")[0], tag.split("_lam")[1].split("_s")[0], int(tag.split("_s")[-1])
        d = np.load(path)
        tr = {k[6:]: d[k] for k in d.files if k.startswith("train_")}
        te = {k[5:]: d[k] for k in d.files if k.startswith("test_")}
        for x in (tr, te):
            dh = causal_drift(x["e_exec"], x["episode"])
            x["r_exec"], x["r_cf"] = x["e_exec"] - dh, x["e_cf"] - dh
        mean = tr["r_exec"].mean(0)
        q = conformal_q(np.linalg.norm(tr["r_exec"] - mean, axis=1))
        S_all = np.linalg.norm(te["r_exec"] - mean, axis=1)
        I = te["intervened"]
        if I.sum() < 30:
            continue
        S_e, S_r = S_all[I], np.linalg.norm(te["r_cf"][I] - mean, axis=1)
        delta = np.linalg.norm(te["a_rl"][I] - te["a_exec"][I], axis=1)
        c_E, c_EI, c_R = (S_all <= q).mean(), (S_e <= q).mean(), (S_r <= q).mean()
        ratio = np.maximum(S_r - S_e, 0) / np.maximum(delta, 1e-9)
        L_hat = float(np.quantile(ratio, 0.95))
        h = max(L_hat * delta.mean(), 1e-4)
        kappa = ((S_e > q - h) & (S_e <= q)).mean() / h
        rows.append(dict(env=env, shield=float(lam), seed=seed, c_E=c_E, c_E_given_I=c_EI, c_R=c_R,
                         selection=c_E - c_EI, action_shift=c_EI - c_R, L_hat=L_hat, mean_delta=delta.mean(),
                         kappa_hat=kappa, bound_1a=kappa * L_hat * delta.mean(),
                         bound_holds=(c_EI - c_R) <= kappa * L_hat * delta.mean() + 1e-9))
        # Pre-specified descriptive ablation: larger intervention should expose a larger
        # action-shift term.  Bins are within each shield/seed, so they never pool tasks.
        edges = np.quantile(delta, [0, 1 / 3, 2 / 3, 1])
        for b in range(3):
            lo, hi = edges[b], edges[b + 1]
            sel = (delta >= lo) & ((delta < hi) if b < 2 else (delta <= hi))
            if sel.any():
                bins_rows.append(dict(env=env, shield=float(lam), seed=seed, delta_bin=b,
                                      n=int(sel.sum()), mean_delta=float(delta[sel].mean()),
                                      executed_coverage=float((S_e[sel] <= q).mean()),
                                      rejected_coverage=float((S_r[sel] <= q).mean()),
                                      action_shift=float((S_e[sel] <= q).mean() - (S_r[sel] <= q).mean())))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.dir, "e1_theory_check.csv"), index=False)
    pd.DataFrame(bins_rows).to_csv(os.path.join(args.dir, "e1_intervention_bins.csv"), index=False)
    g = df.groupby(["env", "shield"])[["selection", "action_shift", "L_hat", "mean_delta", "bound_1a"]].mean()
    g["bound_holds_frac"] = df.groupby(["env", "shield"])["bound_holds"].mean()
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(g.to_string())


if __name__ == "__main__":
    main()
