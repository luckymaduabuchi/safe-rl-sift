"""Capacity-controlled E1 ablation: does rejected-action support, not MLP capacity, repair coverage?

For each saved E1 cell, fit two identical MLPs with the same number of labelled transitions:
``executed_only`` uses only executed fit episodes; ``coverage_matched`` replaces half of those
rows with clone-labelled rejected actions from the same fit episodes.  Both use the same final
executed calibration episodes and are evaluated on fresh rejected clone labels.  The latter is an
oracle diagnostic, never a deployable method: its purpose is to test the missing-support mechanism.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

from scripts.shield_calibration import causal_drift, conformal_q, fit_mlp, knn_dist, local_features, split_episode_roles


def analyse(path):
    tag = os.path.basename(path)[:-4]
    env, lam, seed = tag.split("_lam")[0], tag.split("_lam")[1].split("_s")[0], int(tag.rsplit("_s", 1)[1])
    raw, rng = np.load(path), np.random.default_rng(seed)
    tr = {k[6:]: raw[k] for k in raw.files if k.startswith("train_")}
    te = {k[5:]: raw[k] for k in raw.files if k.startswith("test_")}
    for d in (tr, te):
        drift = causal_drift(d["e_exec"], d["episode"])
        d["e_exec"], d["e_cf"] = d["e_exec"] - drift, d["e_cf"] - drift
    fit, _, cal = split_episode_roles(tr["episode"], rng)
    x_e, x_r = local_features(tr["obs"], tr["a_exec"]), local_features(tr["obs"], tr["a_rl"])
    rej_fit = np.flatnonzero(fit & tr["intervened"])
    if len(rej_fit) < 2:
        return []
    fit_idx = np.flatnonzero(fit)
    # Fixed total label budget and architecture in both arms.
    n_rej = len(fit_idx) // 2
    repl = len(rej_fit) < n_rej
    chosen_rej = rng.choice(rej_fit, n_rej, replace=repl)
    chosen_exec = rng.choice(fit_idx, len(fit_idx) - n_rej, replace=False)
    arms = {
        "executed_only": (x_e[fit_idx], tr["e_exec"][fit_idx]),
        "coverage_matched_oracle": (np.vstack([x_e[chosen_exec], x_r[chosen_rej]]),
                                    np.vstack([tr["e_exec"][chosen_exec], tr["e_cf"][chosen_rej]])),
    }
    x_test, y_test = local_features(te["obs"], te["a_rl"])[te["intervened"]], te["e_cf"][te["intervened"]]
    rows = []
    for arm, (x_fit, y_fit) in arms.items():
        mu, sd = x_fit.mean(0), x_fit.std(0) + 1e-6
        z = lambda x: (x - mu) / sd
        pred = fit_mlp(z(x_fit), y_fit, seed=seed)
        score = np.linalg.norm(tr["e_exec"][cal] - pred(z(x_e[cal])), axis=1)
        q = conformal_q(score)
        err = np.linalg.norm(y_test - pred(z(x_test)), axis=1)
        rows.append(dict(env=env, shield=lam, seed=seed, arm=arm, labels=len(x_fit),
                         rejected_coverage=float((err <= q).mean()), mean_width=float(q),
                         rejected_support_distance=float(knn_dist(z(x_fit), z(x_test)).mean())))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/e1")
    args = ap.parse_args()
    rows = [r for p in sorted(glob.glob(os.path.join(args.dir, "raw", "*.npz"))) for r in analyse(p)]
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(args.dir, "matched_action_coverage.csv"), index=False)
    if not out.empty:
        print(out.groupby(["env", "shield", "arm"])[["rejected_coverage", "rejected_support_distance"]].mean().to_string())


if __name__ == "__main__":
    main()
