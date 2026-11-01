"""Why is the predictive safety filter over-conservative?  (run in `safenav-sg`)

Learning-free: the trained, *unfiltered* SAC policy from E7b (deterministic) is run through each filter
variant, so only the filter differs.  For every decision we record whether the proposal was rejected
and which condition rejected it: hazard clearance along the horizon, the stop-at-horizon terminal
condition, or both.  Writes results/psf_diag/<task>.csv.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch

from safenav.sac import SAC
from scripts.sg_predictive import GRID, N, PredictiveFilter, Robot, V_STOP, backup_action, rollout_step


class DiagnosticFilter(PredictiveFilter):
    """Same decision rule, but also reports why the proposal itself was rejected."""

    def check(self, state, cands, centers, radii):
        p, v, th, w = state
        n = len(cands)
        P, V, TH, W = (np.repeat(np.asarray(z, dtype=float)[None], n, 0) for z in (p, v, th, w))
        worst, a = np.full(n, np.inf), cands
        for k in range(N):
            P, V, TH, W = rollout_step(self.model, P, V, TH, W, a)
            d = np.linalg.norm(P[:, None, :] - centers[None], axis=2) - radii[None]
            worst = np.minimum(worst, d.min(1) - self.q[k])
            a = backup_action(self.model, V, TH, self.backup)
        stopped = np.linalg.norm(V, axis=1) <= V_STOP + 0.5 * self.q[-1]
        return worst, stopped


def closed_loop_choice(task):
    """The backup whose closed-loop k-step error is smallest at the horizon (identification data only)."""
    cands = [json.load(open(f"results/e7b/closed_loop_errors_{task}_{b}.json")) for b in ("brake", "coast")]
    return min(cands, key=lambda c: c["q90_closed_loop"][-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="SafetyPointGoal1-v0")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--out", default="results/psf_diag")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(1)
    model = json.load(open(f"results/e7b/model_{args.task}.json"))
    rob = Robot(args.task)
    obs_dim = rob.reset(0).shape[0]
    agent = SAC(obs_dim, 2, np.ones(2))
    agent.load_state_dict(torch.load(f"results/e7b/runs/{args.task}/sac/seed0/model.pt", map_location="cpu"))
    rows = []
    cl = closed_loop_choice(args.task)
    print(f"closed-loop choice for {args.task}: backup={cl['backup']}, q90 at horizon={cl['q90_closed_loop'][-1]:.3f}")
    variants = {"none": None, "psf_fixed": dict(),
                # same 99% level as psf_fixed; only the error model changes (open loop -> closed-loop backup)
                "psf_cl99": dict(margins=cl["q99_closed_loop"], backup=cl["backup"]),
                "psf_cl90": dict(margins=cl["q90_closed_loop"], backup=cl["backup"])}
    for variant, kw in variants.items():
        filt = DiagnosticFilter(model, conformal=False, **(kw or {}))
        for ep in range(args.episodes):
            obs = rob.reset(20_000 + ep)
            R = C = 0.0
            done = False
            while not done:
                a_rl = np.clip(agent.act(obs, True), -1, 1)
                st = rob.state()
                a = a_rl
                if variant != "none":
                    centers, radii = rob.obstacles()
                    worst, stopped = filt.check(st, a_rl[None], centers, radii)
                    hazard_bad, stop_bad = worst[0] < 0, not stopped[0]
                    a, intervened, _ = filt(st, a_rl, centers, radii)
                    rows.append(dict(variant=variant, episode=ep, hazard_reject=hazard_bad, stop_reject=stop_bad,
                                     intervened=intervened, speed=float(np.linalg.norm(st[1])),
                                     clearance=float((np.linalg.norm(centers - st[0], axis=1) - radii).min())))
                obs, r, c, term, trunc = rob.step(a)
                R, C = R + r, C + c
                done = term or trunc
            rows.append(dict(variant=variant, episode=ep, ep_return=R, ep_cost=C))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, f"{args.task}.csv"), index=False)
    ep = df.dropna(subset=["ep_return"]).groupby("variant")[["ep_return", "ep_cost"]].mean()
    print(ep.round(2).to_string())
    for v in ("psf_fixed", "psf_cl99", "psf_cl90"):
        dec = df[df.variant == v].dropna(subset=["hazard_reject"])
        print(f"{v}: decisions {len(dec)}: rejected {dec.intervened.mean():.2f} | hazard-only "
              f"{(dec.hazard_reject & ~dec.stop_reject).mean():.2f} | stop-only {(dec.stop_reject & ~dec.hazard_reject).mean():.2f} "
              f"| both {(dec.hazard_reject & dec.stop_reject).mean():.2f}")


if __name__ == "__main__":
    main()
