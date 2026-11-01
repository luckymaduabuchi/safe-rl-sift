"""Calibration of a SAC-Lagrangian cost critic: Qc(s, pi(s)) vs Monte-Carlo discounted cost-to-go
measured on the stochastic policy's own rollouts."""
import argparse
import glob
import os

import numpy as np
import torch

from safenav.env import PointNavEnv
from safenav.evaluate import load_run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--episodes", type=int, default=30)
    args = ap.parse_args()
    torch.set_num_threads(1)
    for rd in sorted(set(d for pat in args.run_dirs for d in glob.glob(pat))):
        agent, cfg, env_cfg = load_run(rd)
        gamma_c = agent.cost_gamma
        env = PointNavEnv(env_cfg)
        preds, targets, in_obstacle = [], [], []
        for ep in range(args.episodes):
            obs, _ = env.reset(seed=50_000 + ep)
            ep_obs, ep_act, ep_cost = [], [], []
            done = False
            while not done:
                a = agent.act(obs)
                ep_obs.append(obs)
                ep_act.append(a)
                obs, _, term, trunc, info = env.step(a)
                ep_cost.append(info["cost"])
                done = term or trunc
            g, ctg = 0.0, []
            for c in reversed(ep_cost):
                g = c + gamma_c * g
                ctg.append(g)
            ctg = ctg[::-1]
            with torch.no_grad():
                o = torch.as_tensor(np.array(ep_obs), dtype=torch.float32)
                a = torch.as_tensor(np.array(ep_act), dtype=torch.float32)
                preds += agent.qc_reduce(*agent.qc(o, a)).numpy().tolist()  # twin or ensemble
            targets += ctg
            in_obstacle += ep_cost
        p, t, inob = map(np.array, (preds, targets, in_obstacle))
        corr = np.corrcoef(p, t)[0, 1] if p.std() > 0 and t.std() > 0 else np.nan
        print(f"{rd}\n  mean Qc {p.mean():7.3f}   mean MC cost-to-go {t.mean():7.3f}   "
              f"ratio {p.mean() / max(t.mean(), 1e-9):.3f}   corr {corr:.3f}   "
              f"Qc in-obstacle {p[inob > 0].mean() if (inob > 0).any() else np.nan:7.3f} "
              f"vs MC {t[inob > 0].mean() if (inob > 0).any() else np.nan:7.3f}   lambda {agent.lam:.2f}")


if __name__ == "__main__":
    main()
