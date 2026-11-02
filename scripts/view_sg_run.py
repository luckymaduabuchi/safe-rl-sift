"""Play a trained predictive-filter Safety-Gymnasium policy in MuJoCo's native 3-D viewer."""
import argparse
import json
import os
import time

import numpy as np
import torch

from scripts.sg_predictive import A_MAX, PredictiveFilter, Robot, SAC, closed_loop_choice, M


def main():
    ap = argparse.ArgumentParser(description="View a completed sg_predictive run in native 3-D")
    ap.add_argument("run_dir", help=".../runs/<task>/<method>/seed<N>, containing model.pt")
    ap.add_argument("--seed", type=int, default=10_000)
    ap.add_argument("--steps", type=int, default=500, help="macro-steps; each contains %d simulator steps" % M)
    ap.add_argument("--fps", type=int, default=12)
    args = ap.parse_args()
    with open(os.path.join(args.run_dir, "run_metadata.json")) as f:
        meta = json.load(f)
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(args.run_dir))))
    with open(os.path.join(root, "model_%s.json" % meta["task"])) as f:
        model = json.load(f)
    rob = Robot(meta["task"], render_mode="human")
    obs = rob.reset(args.seed)
    agent = SAC(obs.shape[0], 2, np.full(2, A_MAX))
    agent.load_state_dict(torch.load(os.path.join(args.run_dir, "model.pt"), map_location="cpu"))
    if meta["method"] == "sac":
        filt = None
    elif meta["method"] == "psf_cl":
        choice = closed_loop_choice(meta["task"], root)
        filt = PredictiveFilter(model, conformal=False, margins=choice["q99_closed_loop"], backup=choice["backup"])
    else:
        filt = PredictiveFilter(model, conformal=meta["method"] == "psf")
    if filt is not None:
        filt.reset()
    print("3-D trained-policy view:", meta, flush=True)
    try:
        for step in range(args.steps):
            started = time.perf_counter()
            proposal = np.clip(agent.act(obs, deterministic=True), -1, 1)
            state = rob.state()
            action, intervened = proposal, False
            if filt is not None:
                action, intervened, _ = filt(state, proposal, *rob.obstacles())
            obs, reward, cost, term, trunc = rob.step(action)
            if filt is not None:
                filt.observe(state, action, rob.state())
            rob.env.render()
            if step % 25 == 0:
                print(f"step {step:4d} reward {reward:7.3f} cost {cost:5.2f} intervened {intervened}", flush=True)
            if term or trunc:
                obs = rob.reset(args.seed + step + 1)
                if filt is not None:
                    filt.reset()
            time.sleep(max(0.0, 1 / max(1, args.fps) - (time.perf_counter() - started)))
    finally:
        rob.env.close()


if __name__ == "__main__":
    main()
