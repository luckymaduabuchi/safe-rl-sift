"""Support-distance-stratified coverage/width audit for immutable E1-SG data.

The bin edges are the 50th, 90th, and 99th percentiles of distances on the
executed tuning split.  They are determined before final calibration and test
labels are read.  Outputs are descriptive seed-level rows; use seeds, not
transitions, as the independent unit in any inference.
"""
import argparse
import glob
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

from scripts.sg_calibration import features
from scripts.shield_calibration import (choose_beta, conformal_q, fit_mlp,
                                        knn_dist, split_episode_roles)


BIN_NAMES = ("<p50", "p50--p90", "p90--p99", ">p99")


def one(path, alpha):
    torch.set_num_threads(1)
    name = os.path.basename(path)[:-4]
    task, rest = name.split("_lam", 1)
    shield, seed_s = rest.split("_s", 1)
    seed = int(seed_s)
    raw = np.load(path)
    train = {k[6:]: raw[k] for k in raw.files if k.startswith("train_")}
    test = {k[5:]: raw[k] for k in raw.files if k.startswith("test_")}
    rng = np.random.default_rng(seed)
    fit, tune, cal = split_episode_roles(train["episode"], rng)
    X, R = train["x_exec"], train["r_exec"]
    mu, sd = X[fit].mean(0), X[fit].std(0) + 1e-6
    z = lambda x: (x - mu) / sd
    model = fit_mlp(z(X[fit]), R[fit], seed=seed)
    score_tune = np.linalg.norm(R[tune] - model(z(X[tune])), axis=1)
    distance_tune = knn_dist(z(X[fit]), z(X[tune]))
    edges = np.quantile(distance_tune, [.5, .9, .99])
    beta = choose_beta(score_tune, distance_tune, edges, rng, alpha=alpha)
    score_cal = np.linalg.norm(R[cal] - model(z(X[cal])), axis=1)
    distance_cal = knn_dist(z(X[fit]), z(X[cal]))
    q_global = conformal_q(score_cal, alpha)
    q_support = conformal_q(score_cal / (1 + beta * distance_cal), alpha)
    result = []
    cases = {"executed": (test["x_exec"], test["r_exec"]),
             "rejected": (test["x_rej"][test["intervened"]], test["r_rej"][test["intervened"]])}
    for set_name, (x, r) in cases.items():
        distance = knn_dist(z(X[fit]), z(x))
        error = np.linalg.norm(r - model(z(x)), axis=1)
        code = np.digitize(distance, edges)
        for method, width in (("global_mlp", np.full(len(error), q_global)),
                              ("sift", q_support * (1 + beta * distance))):
            for bin_id, bin_name in enumerate(BIN_NAMES):
                keep = code == bin_id
                if keep.any():
                    result.append(dict(task=task, shield=float(shield), seed=seed, set=set_name,
                                       method=method, support_bin=bin_name, n=int(keep.sum()),
                                       coverage=float((error[keep] <= width[keep]).mean()),
                                       mean_width=float(width[keep].mean()),
                                       mean_error=float(error[keep].mean()),
                                       mean_distance=float(distance[keep].mean()), beta=float(beta)))
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--task", default="SafetyCarGoal1-v0")
    ap.add_argument("--shield", type=float, default=1.0)
    ap.add_argument("--alpha", type=float, default=.10)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if os.path.exists(args.out):
        ap.error(f"refusing to overwrite existing output: {args.out}")
    pattern = os.path.join(args.source, "raw", f"{args.task}_lam{args.shield}_s*.npz")
    paths = sorted(glob.glob(pattern))
    if not paths:
        ap.error("no raw files match " + pattern)
    os.makedirs(args.out)
    with Pool(args.workers) as pool:
        rows = [row for group in pool.starmap(one, [(path, args.alpha) for path in paths]) for row in group]
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(os.path.join(args.out, "per_seed.csv"), index=False)
    summary = (per_seed.groupby(["set", "method", "support_bin"], as_index=False)
               .agg(n_seeds=("seed", "nunique"), coverage=("coverage", "mean"),
                    mean_width=("mean_width", "mean"), mean_error=("mean_error", "mean"),
                    mean_distance=("mean_distance", "mean"), n_points=("n", "mean")))
    summary.to_csv(os.path.join(args.out, "summary.csv"), index=False)
    print(f"wrote {len(per_seed)} support-bin rows from {len(paths)} immutable trajectories to {args.out}")


if __name__ == "__main__":
    main()
