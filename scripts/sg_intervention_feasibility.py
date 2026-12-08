"""Count baseline predictive-filter interventions without measuring SIFT outcomes.

This is a pre-confirmatory feasibility check.  It loads one trained unfiltered
SAC policy and the fixed predictive filter, then records only the number of
proposed actions changed by the filter.  It does not clone rejected actions,
fit calibration bounds, or report coverage/safety/return comparisons.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch

from safenav.sac import SAC
from scripts.sg_predictive import A_MAX, PredictiveFilter, Robot, closed_loop_choice


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", required=True)
    ap.add_argument("--source", required=True, help="predictive-study directory with model, backup, and SAC run")
    ap.add_argument("--seed", type=int, default=0, help="trained SAC seed to load")
    ap.add_argument("--decisions", type=int, default=3000)
    ap.add_argument("--reset-seed", type=int, default=8_000_000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    model_path = os.path.join(args.source, f"model_{args.task}.json")
    model = json.load(open(model_path))
    rob = Robot(args.task)
    obs = rob.reset(args.reset_seed)
    agent = SAC(obs.shape[0], 2, np.ones(2))
    policy_path = os.path.join(args.source, "runs", args.task, "sac", f"seed{args.seed}", "model.pt")
    agent.load_state_dict(torch.load(policy_path, map_location="cpu", weights_only=True))
    choice = closed_loop_choice(args.task, args.source)
    filt = PredictiveFilter(model, conformal=False, margins=choice["q99_closed_loop"], backup=choice["backup"])
    rng_seed = args.reset_seed
    changed = episodes = 0
    for t in range(args.decisions):
        torch.manual_seed(rng_seed + t)
        proposal = np.clip(agent.act(obs, deterministic=False), -A_MAX, A_MAX)
        state = rob.state()
        action, intervened, _ = filt(state, proposal, *rob.obstacles())
        obs, _, _, term, trunc = rob.step(action)
        filt.observe(state, action, rob.state())
        changed += int(intervened)
        if term or trunc:
            episodes += 1
            obs = rob.reset(rng_seed + episodes)
            filt.reset()
    row = dict(task=args.task, trained_policy_seed=args.seed, decisions=args.decisions,
               interventions=changed, intervention_rate=changed / max(args.decisions, 1),
               completed_episodes=episodes, backup=choice["backup"])
    pd.DataFrame([row]).to_csv(os.path.join(args.out, "intervention_feasibility.csv"), index=False)
    print(json.dumps(row, indent=2))


if __name__ == "__main__":
    main()
