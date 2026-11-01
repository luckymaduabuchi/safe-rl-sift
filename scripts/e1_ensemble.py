"""E1 addendum: compare the support-aware bound with a conformalised deep-ensemble bound on the saved E1
data (results/e1/raw/*.npz), using identical episode splits, base predictor and features.

Bounds (all split-conformal at 90% on held-out executed episodes):
  mlp_global    one MLP, width q
  mlp_support   one MLP, width q (1 + beta d(s, a)), beta chosen on executed data (SIFT)
  ensemble      5 bootstrap MLPs, width q (std + s0)                         (deep-ensemble baseline)
Writes results/e1/e1_ensemble_rows.csv and e1_ensemble_summary.csv.
"""
import glob
import os
import argparse
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

from scripts.shield_calibration import (choose_beta, causal_drift, conformal_q, fit_mlp, knn_dist,
                                        local_features, split_episode_roles)


def ensemble(zx, y, seed, n=5):
    rng = np.random.default_rng(seed)
    members = []
    for k in range(n):
        boot = rng.choice(len(zx), len(zx), replace=True)
        members.append(fit_mlp(zx[boot], y[boot], seed=seed * 10 + k))
    def predict(z):
        outs = np.stack([m(z) for m in members])
        return outs.mean(0), np.linalg.norm(outs.std(0), axis=-1)
    return predict


def analyse_file(path):
    torch.set_num_threads(1)
    tag = os.path.basename(path)[:-4]
    env, lam, seed = tag.split("_")[0], tag.split("_lam")[1].split("_s")[0], int(tag.split("_s")[-1])
    d = np.load(path)
    tr = {k[6:]: d[k] for k in d.files if k.startswith("train_")}
    te = {k[5:]: d[k] for k in d.files if k.startswith("test_")}
    for x in (tr, te):
        dh = causal_drift(x["e_exec"], x["episode"])
        x["e_exec"], x["e_cf"] = x["e_exec"] - dh, x["e_cf"] - dh
    rng = np.random.default_rng(seed)
    X = local_features(tr["obs"], tr["a_exec"])
    fit, tune, cal = split_episode_roles(tr["episode"], rng)
    mu, sd = X[fit].mean(0), X[fit].std(0) + 1e-6
    z = lambda a: (a - mu) / sd
    sets = {"executed": (local_features(te["obs"], te["a_exec"]), te["e_exec"], np.ones(len(te["obs"]), bool)),
            "rejected": (local_features(te["obs"], te["a_rl"]), te["e_cf"], te["intervened"])}
    rows = []
    mlp = fit_mlp(z(X[fit]), tr["e_exec"][fit], seed=seed)
    s_tune = np.linalg.norm(tr["e_exec"][tune] - mlp(z(X[tune])), axis=1)
    d_tune = knn_dist(z(X[fit]), z(X[tune]))
    beta = choose_beta(s_tune, d_tune, np.quantile(d_tune, [0.5, 0.9, 0.99]), rng)
    s_cal = np.linalg.norm(tr["e_exec"][cal] - mlp(z(X[cal])), axis=1)
    d_cal = knn_dist(z(X[fit]), z(X[cal]))
    ens = ensemble(z(X[fit]), tr["e_exec"][fit], seed)
    m_cal, sd_cal = ens(z(X[cal]))
    s0 = float(np.median(sd_cal)) + 1e-9
    q_ens = conformal_q(np.linalg.norm(tr["e_exec"][cal] - m_cal, axis=1) / (sd_cal + s0))
    q_glob = conformal_q(s_cal)
    q_sup = conformal_q(s_cal / (1 + beta * d_cal))
    for name, (x, e, mask) in sets.items():
        if mask.sum() == 0:
            continue
        x, e = x[mask], e[mask]
        dd = knn_dist(z(X[fit]), z(x))
        err_mlp = np.linalg.norm(e - mlp(z(x)), axis=1)
        m_e, sd_e = ens(z(x))
        err_ens = np.linalg.norm(e - m_e, axis=1)
        for bound, err, width in (("mlp_global", err_mlp, np.full(len(e), q_glob)),
                                  ("mlp_support", err_mlp, q_sup * (1 + beta * dd)),
                                  ("ensemble", err_ens, q_ens * (sd_e + s0))):
            rows.append(dict(env=env, shield=lam, seed=seed, set=name, bound=bound, n=len(e),
                             coverage=float((err <= width).mean()), mean_width=float(width.mean())))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/e1", help="E1 result directory containing raw/*.npz")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    files = sorted(f for f in glob.glob(os.path.join(args.dir, "raw", "*.npz")) if "lamnone" not in f)
    with Pool(args.workers) as pool:
        rows = [r for rr in pool.map(analyse_file, files) for r in rr]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.dir, "e1_ensemble_rows.csv"), index=False)
    w = df.pivot_table(index=["env", "shield", "seed", "bound"], columns="set", values=["coverage", "mean_width"]).reset_index()
    w.columns = ["_".join(c).strip("_") for c in w.columns]
    w["gap"] = w["coverage_executed"] - w["coverage_rejected"]
    summ = w.groupby(["env", "bound"]).agg(cov_exec=("coverage_executed", "mean"), cov_rej=("coverage_rejected", "mean"),
                                           gap=("gap", "mean"), width_exec=("mean_width_executed", "mean"),
                                           width_rej=("mean_width_rejected", "mean"))
    summ.to_csv(os.path.join(args.dir, "e1_ensemble_summary.csv"))
    w.to_csv(os.path.join(args.dir, "e1_ensemble_per_seed.csv"), index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(summ.to_string())


if __name__ == "__main__":
    main()
