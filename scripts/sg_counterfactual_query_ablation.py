"""Oracle counterfactual-query ablation on immutable Safety-Gymnasium data.

This is deliberately an *offline oracle ablation*, not a deployable safe-RL
algorithm.  From an already-collected frozen calibration trajectory it permits
the residual learner to use a prespecified fraction of rejected-action labels
obtained by exact simulator clones.  The held-out test clone labels are never
used for fitting, tuning, or calibration.

It answers a narrow question: if a simulator were allowed to reveal some
otherwise missing rejected-action outcomes, how much of the observed coverage
gap could be removed by learning the residual directly?  It does not compare
online policies, sample efficiency, or real-world deployability: each query is
privileged simulator supervision and its count is reported explicitly.

Example (run after a one-seed smoke test):
  python -m scripts.sg_counterfactual_query_ablation \
    --source results/neurips_20261025_corrected_e1_sg \
    --out results/counterfactual_query_cargoal1 \
    --task SafetyCarGoal1-v0 --shield 1.0 --seeds 0 1 2 3 4 5 6 7 8 9 \
    --query-fractions 0 .10 .25 1 --workers 4
"""
import argparse
import glob
import json
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

from scripts.shield_calibration import (choose_beta, conformal_q, fit_mlp,
                                        knn_dist, split_episode_roles)


def _raw_path(source, task, shield, seed):
    return os.path.join(source, "raw", f"{task}_lam{shield}_s{seed}.npz")


def _load(path):
    raw = np.load(path)
    return ({k[6:]: raw[k] for k in raw.files if k.startswith("train_")},
            {k[5:]: raw[k] for k in raw.files if k.startswith("test_")})


def _sample_queries(fit, episode, intervened, fraction, rng):
    """Select only fitting-split rejected labels, stratified at the episode level.

    The selection is independent of clone error, residual score, and test data.
    Sampling complete episodes avoids treating adjacent within-trajectory points
    as independent query opportunities.  A nonzero fraction keeps one eligible
    episode when possible so a smoke test actually exercises the oracle arm.
    """
    eligible = np.unique(episode[fit & intervened])
    if fraction <= 0 or len(eligible) == 0:
        return np.zeros_like(fit, dtype=bool)
    take = min(len(eligible), max(1, int(np.ceil(fraction * len(eligible)))))
    selected = rng.choice(eligible, size=take, replace=False)
    return fit & intervened & np.isin(episode, selected)


def one(path, query_fraction, alpha):
    # Each process is an independent small neural fit.  Constraining its BLAS/
    # Torch work prevents a four-worker experiment from oversubscribing a
    # shared CPU and makes its recorded wall clock meaningful.
    import torch
    torch.set_num_threads(1)
    name = os.path.basename(path)[:-4]
    task, rest = name.split("_lam", 1)
    shield, seed_txt = rest.split("_s", 1)
    seed = int(seed_txt)
    train, test = _load(path)
    rng = np.random.default_rng(seed)
    fit, tune, cal = split_episode_roles(train["episode"], rng)
    query = _sample_queries(fit, train["episode"], train["intervened"], query_fraction, rng)

    # Standardisation is fixed from executed fit data.  Counterfactual labels
    # extend only the response set, so the oracle never changes the feature
    # normalisation or sees test covariates.
    X, R = np.asarray(train["x_exec"], float), np.asarray(train["r_exec"], float)
    mu, sd = X[fit].mean(0), X[fit].std(0) + 1e-6
    z = lambda x: (np.asarray(x, float) - mu) / sd
    X_fit = np.concatenate([X[fit], train["x_rej"][query]])
    R_fit = np.concatenate([R[fit], train["r_rej"][query]])
    predictor = fit_mlp(z(X_fit), R_fit, seed=seed)

    # Beta selection and the split-conformal quantile remain strictly executed
    # data, enabling a direct test of what extra residual labels change.
    tune_score = np.linalg.norm(R[tune] - predictor(z(X[tune])), axis=1)
    fit_z = z(X_fit)
    d_tune = knn_dist(fit_z, z(X[tune]))
    beta = choose_beta(tune_score, d_tune, np.quantile(d_tune, [.5, .9, .99]), rng, alpha=alpha)
    cal_score = np.linalg.norm(R[cal] - predictor(z(X[cal])), axis=1)
    q_global = conformal_q(cal_score, alpha)
    q_support = conformal_q(cal_score / (1 + beta * knn_dist(fit_z, z(X[cal]))), alpha)

    rows = []
    test_sets = {
        "executed": (test["x_exec"], test["r_exec"]),
        "rejected": (test["x_rej"][test["intervened"]], test["r_rej"][test["intervened"]]),
    }
    for set_name, (x, r) in test_sets.items():
        if len(r) == 0:
            continue
        error = np.linalg.norm(r - predictor(z(x)), axis=1)
        distance = knn_dist(fit_z, z(x))
        for bound, width in (("global", np.full(len(error), q_global)),
                             ("support", q_support * (1 + beta * distance))):
            rows.append(dict(task=task, shield=float(shield), seed=seed,
                             query_fraction=float(query_fraction), bound=bound,
                             set=set_name, n=int(len(error)), coverage=float((error <= width).mean()),
                             mean_width=float(width.mean()), mean_error=float(error.mean()),
                             mean_support_distance=float(distance.mean()), beta=float(beta),
                             executed_fit_n=int(fit.sum()), queried_rejected_n=int(query.sum()),
                             queried_episode_n=int(len(np.unique(train["episode"][query]))),
                             calibration_n=int(cal.sum()), protocol="offline_oracle_query_ablation"))
    return rows


def _job(args):
    return one(*args)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", required=True, help="immutable E1-SG directory containing raw/*.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--task", default="SafetyCarGoal1-v0")
    ap.add_argument("--shield", type=float, default=1.0)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    ap.add_argument("--query-fractions", nargs="+", type=float, default=[0.0, .10, .25, 1.0])
    ap.add_argument("--alpha", type=float, default=.10)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if not (0 < args.alpha < 1) or any(not 0 <= x <= 1 for x in args.query_fractions):
        ap.error("--alpha must be in (0,1) and query fractions in [0,1]")
    if os.path.exists(args.out):
        ap.error(f"refusing to overwrite existing output: {args.out}")
    paths = [_raw_path(args.source, args.task, args.shield, seed) for seed in args.seeds]
    missing = [p for p in paths if not os.path.isfile(p)]
    if missing:
        ap.error("missing frozen raw files, e.g. " + missing[0])
    os.makedirs(args.out)
    jobs = [(path, fraction, args.alpha) for path in paths for fraction in args.query_fractions]
    with Pool(args.workers) as pool:
        rows = [row for result in pool.imap_unordered(_job, jobs) for row in result]
    frame = pd.DataFrame(rows).sort_values(["query_fraction", "bound", "set", "seed"])
    frame.to_csv(os.path.join(args.out, "per_seed.csv"), index=False)
    summary = (frame.groupby(["query_fraction", "bound", "set"], as_index=False)
               .agg(n_seeds=("seed", "nunique"), coverage=("coverage", "mean"),
                    mean_width=("mean_width", "mean"), mean_error=("mean_error", "mean"),
                    queried_rejected_n=("queried_rejected_n", "mean"),
                    queried_episode_n=("queried_episode_n", "mean")))
    summary.to_csv(os.path.join(args.out, "summary.csv"), index=False)
    with open(os.path.join(args.out, "protocol.json"), "w") as f:
        json.dump(vars(args) | {"design": "offline oracle simulator-query ablation",
                                "test_labels_used_for_fit": False,
                                "calibration_labels": "executed only",
                                "not_a_policy_retraining_or_deployable_baseline": True}, f, indent=2)
    print(f"wrote {len(frame)} rows from {len(paths)} immutable trajectories to {args.out}")


if __name__ == "__main__":
    main()
