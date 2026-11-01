"""Closed-loop vs open-loop k-step prediction error of the predictive filter's model (run in `safenav-sg`).

Open loop (what psf_fixed uses): the model rolled forward with the actions that were executed.
Closed loop (what the filter actually relies on after its first step): the braking backup, recomputed
from the *current* state at every decision, both in the real simulator and in the model.  A stabilising
backup damps velocity errors (the closed-loop error dynamics contract), so its k-step position error
should saturate instead of growing with k.

From random states, apply one random action, then the braking backup for N - 1 decisions, in the real
environment; compare with the model's prediction of the same closed-loop rollout.
Writes results/e7b/closed_loop_errors_<task>.json.
"""
import argparse
import json

import numpy as np

from scripts.sg_predictive import N, Robot, backup_action, rollout_step


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="SafetyPointGoal1-v0")
    ap.add_argument("--samples", type=int, default=600)
    ap.add_argument("--backup", default="brake", choices=["brake", "coast"])
    ap.add_argument("--out", default="results/e7b", help="predictive-filter run directory")
    args = ap.parse_args()
    model = json.load(open(f"{args.out}/model_{args.task}.json"))
    rob, rng = Robot(args.task), np.random.default_rng(1)
    errs = {k: [] for k in range(1, N + 1)}
    ep = 0
    rob.reset(700_000)
    while len(errs[N]) < args.samples:
        for _ in range(rng.integers(1, 15)):  # reach a random, moving state
            _, _, _, term, trunc = rob.step(rng.uniform(-1, 1, 2))
            if term or trunc:
                ep += 1
                rob.reset(700_000 + ep)
        x_model = tuple(np.asarray(z, dtype=float)[None] for z in rob.state())
        a_real = a_model = rng.uniform(-1, 1, 2)  # the same first action in both
        done = False
        for k in range(1, N + 1):
            x_model = rollout_step(model, *x_model, a_model[None])
            _, _, _, term, trunc = rob.step(a_real)
            done = term or trunc
            if done:
                break
            errs[k].append(float(np.linalg.norm(x_model[0][0] - rob.state()[0])))
            # each rollout continues closed loop on its *own* state
            s = rob.state()
            a_real = backup_action(model, np.asarray(s[1])[None], np.asarray([s[2]]), args.backup)[0]
            a_model = backup_action(model, x_model[1], x_model[2], args.backup)[0]
        if done:
            ep += 1
            rob.reset(700_000 + ep)
    q_cl = [float(np.quantile(errs[k], 0.9)) for k in range(1, N + 1)]
    # final speed after the backup: does it actually stop the robot?
    out = dict(task=args.task, backup=args.backup, q90_closed_loop=q_cl, q99_closed_loop=[float(np.quantile(errs[k], 0.99)) for k in range(1, N + 1)],
               q99_open_loop_fixed=model["q_fixed"], samples=len(errs[N]))
    json.dump(out, open(f"{args.out}/closed_loop_errors_{args.task}_{args.backup}.json", "w"), indent=2)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
