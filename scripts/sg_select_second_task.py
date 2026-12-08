"""Pre-registered, no-SIFT task-selection diagnostic for a second external task.

This script deliberately does *not* load a learned policy, construct a safety
filter, fit a conformal bound, or evaluate SIFT.  For each candidate it:

1. identifies the project linear Car model on independent random transitions;
2. measures held-out one-macro-step position errors under random actions; and
3. measures whether high-magnitude actions have larger held-out model error.

The pre-specified score is the mean, over diagnostic seeds, of
``mean_error(highest action-magnitude quartile) - mean_error(lowest quartile)``.
Among candidates satisfying the feasibility gate, the candidate with the largest
positive score is selected.  The gate and all candidate rows are written before
any policy training or calibration run.  This is an environment/model-misfit
diagnostic; it must never be presented as evidence that SIFT works.
"""
import argparse
import json
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

from scripts.sg_predictive import A_MAX, Robot, identify, rollout_step


DEFAULT_CANDIDATES = ("SafetyCarGoal0-v0", "SafetyCarGoal2-v0")


def heldout_diagnostic(task, seed, n_fit, n_test):
    """Fit the fixed project model independently, then measure held-out error."""
    model = identify(task, n=n_fit, seed=100_000 + seed)
    rng = np.random.default_rng(200_000 + seed)
    rob = Robot(task)
    obs = rob.reset(300_000 + seed)
    del obs
    errors, magnitudes, costs = [], [], []
    episode = 0
    while len(errors) < n_test:
        state = rob.state()
        action = rng.uniform(-A_MAX, A_MAX, 2)
        pred_pos, *_ = rollout_step(
            model,
            np.asarray(state[0], dtype=float)[None],
            np.asarray(state[1], dtype=float)[None],
            np.asarray([state[2]], dtype=float),
            np.asarray([state[3]], dtype=float),
            action[None],
        )
        _, _, cost, term, trunc = rob.step(action)
        true_pos = rob.state()[0]
        errors.append(float(np.linalg.norm(true_pos - pred_pos[0])))
        magnitudes.append(float(np.linalg.norm(action)))
        costs.append(float(cost))
        if term or trunc:
            episode += 1
            rob.reset(300_000 + seed + episode)
    errors, magnitudes, costs = map(np.asarray, (errors, magnitudes, costs))
    lo, hi = np.quantile(magnitudes, [0.25, 0.75])
    low, high = errors[magnitudes <= lo], errors[magnitudes >= hi]
    return dict(
        task=task,
        seed=seed,
        n_fit=n_fit,
        n_test=n_test,
        velocity_r2=float(model["r2_v"]),
        mean_position_error=float(errors.mean()),
        low_action_error=float(low.mean()),
        high_action_error=float(high.mean()),
        action_error_difference=float(high.mean() - low.mean()),
        action_error_ratio=float(high.mean() / max(low.mean(), 1e-12)),
        random_action_cost_rate=float(np.mean(costs > 0)),
    )


def _job(args):
    row = heldout_diagnostic(*args)
    print(
        f"done {row['task']} seed={row['seed']} R2={row['velocity_r2']:.3f} "
        f"high-low={row['action_error_difference']:.5f}",
        flush=True,
    )
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidates", nargs="+", default=list(DEFAULT_CANDIDATES))
    ap.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 41])
    ap.add_argument("--n-fit", type=int, default=3000)
    ap.add_argument("--n-test", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if os.path.exists(os.path.join(args.out, "selection.json")):
        ap.error(f"refusing to overwrite completed selection output: {args.out}")
    if len(set(args.candidates)) != len(args.candidates):
        ap.error("candidates must be unique")
    os.makedirs(args.out, exist_ok=True)
    protocol = {
        "design": "pre_training_no_sift_second_task_selection",
        "candidates": args.candidates,
        "seeds": args.seeds,
        "n_fit": args.n_fit,
        "n_test": args.n_test,
        "selection_score": "mean held-out high-quartile minus low-quartile action-magnitude position error",
        "feasibility_gate": {
            "minimum_mean_velocity_r2": 0.30,
            "requires_positive_mean_action_error_difference": True,
        },
        "excludes": ["trained policy", "safety filter", "conformal calibration", "SIFT", "coverage", "return", "closed-loop cost"],
    }
    with open(os.path.join(args.out, "protocol.json"), "w") as f:
        json.dump(protocol, f, indent=2)
    jobs = [(task, seed, args.n_fit, args.n_test) for task in args.candidates for seed in args.seeds]
    with Pool(args.workers) as pool:
        rows = list(pool.imap_unordered(_job, jobs))
    per_seed = pd.DataFrame(rows).sort_values(["task", "seed"])
    per_seed.to_csv(os.path.join(args.out, "per_seed.csv"), index=False)
    summary = per_seed.groupby("task", as_index=False).agg(
        mean_velocity_r2=("velocity_r2", "mean"),
        mean_position_error=("mean_position_error", "mean"),
        action_error_difference=("action_error_difference", "mean"),
        action_error_ratio=("action_error_ratio", "mean"),
        random_action_cost_rate=("random_action_cost_rate", "mean"),
    )
    eligible = summary[(summary.mean_velocity_r2 >= 0.30) & (summary.action_error_difference > 0)]
    selected = None if eligible.empty else str(eligible.sort_values("action_error_difference", ascending=False).iloc[0].task)
    summary["eligible"] = summary.task.isin(eligible.task)
    summary.to_csv(os.path.join(args.out, "summary.csv"), index=False)
    with open(os.path.join(args.out, "selection.json"), "w") as f:
        json.dump(protocol | {"selected_task": selected}, f, indent=2)
    print(f"selected_task={selected}")


if __name__ == "__main__":
    main()
