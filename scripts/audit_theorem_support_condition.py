"""Empirically audit the observable premises of Theorem 1(b) on frozen E1 data.

This is deliberately an *empirical diagnostic*, not a proof of the population
theorem.  It reports whether the distance/action relation and beta threshold
hold on held-out intervened actions after choosing the smallest ``sigma`` that
makes the observed relation true.  A future sample can still violate it.

The source must contain immutable custom-E1 ``raw/*.npz`` trajectories.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

from scripts.shield_calibration import (choose_beta, conformal_q, fit_mlp, knn_dist,
                                        split_episode_roles)


def one(path):
    tag = os.path.basename(path)[:-4]
    env, lam = tag.split("_lam", 1)
    shield, seed = lam.split("_s", 1)
    raw = np.load(path)
    tr = {k[6:]: raw[k] for k in raw.files if k.startswith("train_")}
    te = {k[5:]: raw[k] for k in raw.files if k.startswith("test_")}
    I = np.asarray(te["intervened"], bool)
    if not I.any():
        return None
    rng = np.random.default_rng(int(seed))
    fit, tune, cal = split_episode_roles(tr["episode"], rng)
    # The support metric used by SIFT is defined over normalized state-action inputs.
    X, R = np.c_[tr["obs"], tr["a_exec"]], tr["e_exec"]
    mu, sd = X[fit].mean(0), X[fit].std(0) + 1e-6
    z = lambda x: (np.asarray(x, float) - mu) / sd
    model = fit_mlp(z(X[fit]), R[fit], seed=int(seed))
    score_tune = np.linalg.norm(R[tune] - model(z(X[tune])), axis=1)
    d_tune = knn_dist(z(X[fit]), z(X[tune]))
    beta = choose_beta(score_tune, d_tune, np.quantile(d_tune, [0.5, .9, .99]), rng)
    score_cal = np.linalg.norm(R[cal] - model(z(X[cal])), axis=1)
    d_cal = knn_dist(z(X[fit]), z(X[cal]))
    q = conformal_q(score_cal / (1 + beta * d_cal))
    xe = np.c_[te["obs"][I], te["a_exec"][I]]
    xr = np.c_[te["obs"][I], te["a_rl"][I]]
    de, dr = knn_dist(z(X[fit]), z(xe)), knn_dist(z(X[fit]), z(xr))
    delta = np.linalg.norm(te["a_rl"][I] - te["a_exec"][I], axis=1)
    # d_r >= Delta/sigma - d_e iff sigma >= Delta/(d_r+d_e).  The maximum is
    # the smallest observed-data sigma.  It is disclosed as post-hoc.
    sigma = float(np.max(delta / np.maximum(dr + de, 1e-12)))
    support_holds = dr + de + 1e-12 >= delta / sigma
    # Use the held-out residual pair only to form a descriptive local L proxy.
    se = np.linalg.norm(te["e_exec"][I] - model(z(xe)), axis=1)
    sr = np.linalg.norm(te["e_cf"][I] - model(z(xr)), axis=1)
    L = float(np.quantile(np.maximum(sr - se, 0) / np.maximum(delta, 1e-12), .95))
    beta_required = float(2 * L * sigma / max(q, 1e-12))
    event = de > delta / (4 * sigma)
    return dict(env=env, shield=float(shield), seed=int(seed), intervened_n=int(I.sum()),
                sigma_observed_minimum=sigma, support_relation_holds_fraction=float(support_holds.mean()),
                L_proxy_95=L, q_support=q, beta_selected=beta, beta_required_proxy=beta_required,
                beta_condition_holds=bool(beta + 1e-12 >= beta_required),
                theorem_remainder_proxy=float(event.mean()),
                scope="held-out empirical diagnostic; not a population guarantee")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    files = sorted(glob.glob(os.path.join(args.source, "raw", "*.npz")))
    rows = [r for p in files if (r := one(p)) is not None]
    if not rows:
        raise SystemExit("no intervened frozen trajectories found")
    d = pd.DataFrame(rows).sort_values(["env", "shield", "seed"])
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    d.to_csv(args.out, index=False)
    print(f"wrote {len(d)} held-out theorem-condition diagnostics to {args.out}")


if __name__ == "__main__":
    main()
