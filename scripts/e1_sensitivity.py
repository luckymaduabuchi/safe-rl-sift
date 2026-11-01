"""Pre-specified E1 sensitivity analysis for calibration size and nominal coverage.

This is deliberately a simple constant-residual analysis: it varies only the amount of executed
calibration data and alpha, then measures the resulting executed and counterfactual rejected
coverage.  It does not tune on rejected actions.  The MLP/support and ensemble ablations remain
in shield_calibration.py and e1_ensemble.py.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

from scripts.shield_calibration import causal_drift, conformal_q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/e1")
    ap.add_argument("--sizes", type=int, nargs="+", default=[2000, 5000, 10000, 15000])
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.05, 0.1, 0.2])
    args = ap.parse_args()
    rows = []
    for path in sorted(glob.glob(os.path.join(args.dir, "raw", "*.npz"))):
        tag = os.path.basename(path)[:-4]
        env, lam = tag.split("_lam")[0], tag.split("_lam")[1].split("_s")[0]
        seed = int(tag.rsplit("_s", 1)[1])
        d = np.load(path)
        tr = {k[6:]: d[k] for k in d.files if k.startswith("train_")}
        te = {k[5:]: d[k] for k in d.files if k.startswith("test_")}
        tr_e = tr["e_exec"] - causal_drift(tr["e_exec"], tr["episode"])
        te_exec = te["e_exec"] - causal_drift(te["e_exec"], te["episode"])
        te_rej = te["e_cf"] - causal_drift(te["e_exec"], te["episode"])
        I = te["intervened"]
        for n in args.sizes:
            # Preserve time order and use disjoint early fit / later calibration portions.
            sub = min(n, len(tr_e))
            if sub < 20:
                continue
            split = max(1, int(.7 * sub))
            mean = tr_e[:split].mean(0)
            score = np.linalg.norm(tr_e[split:sub] - mean, axis=1)
            for alpha in args.alphas:
                q = conformal_q(score, alpha)
                e_exec = np.linalg.norm(te_exec - mean, axis=1)
                e_rej = np.linalg.norm(te_rej[I] - mean, axis=1)
                rows.append(dict(env=env, shield=lam, seed=seed, train_size=sub, alpha=alpha,
                                 executed_coverage=float((e_exec <= q).mean()),
                                 rejected_coverage=float((e_rej <= q).mean()) if len(e_rej) else np.nan,
                                 gap=float((e_exec <= q).mean() - (e_rej <= q).mean()) if len(e_rej) else np.nan,
                                 intervention_rate=float(I.mean()), bound="constant_no_residual"))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(args.dir, "e1_sensitivity.csv"), index=False)
    print(out.groupby(["env", "shield", "train_size", "alpha"])[["executed_coverage", "rejected_coverage", "gap"]].mean().to_string())


if __name__ == "__main__":
    main()
