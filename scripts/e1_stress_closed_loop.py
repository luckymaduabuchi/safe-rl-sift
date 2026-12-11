"""Does the support term prevent collisions when the true disturbance exceeds the assumed bound?

Fixed-policy counterpart of the old main-study stress test (adaptive 11.0%, SIFT w/o support 8.0%,
SIFT 3.6% collision episodes at 3x disturbance), run with the corrected three-way-split SIFT code.

Design (fixed before any outcome was seen):
  * environment  E1 ``gain`` variant (executed velocity 1.5 a)
  * policy       the frozen unfiltered SAC policy used by E1, sampled stochastically
  * filters      ``sift`` vs ``sift_nosupport`` (identical code, beta forced to 0) and the
                 contraction filter ``adaptive`` as a reference; gamma = 0.5 (paper default)
  * protocol     per seed: 10,000 warm-up executed steps at the nominal disturbance, in which SIFT
                 learns online from executed transitions only; the residual model is then frozen and
                 500 fresh episodes are scored with every true disturbance bound (d_max, delta_max,
                 xi_bar) multiplied by ``scale`` (3.0).  Filters keep their nominal assumptions.
                 Layouts and policy sampling are shared across methods episode by episode.
Primary endpoint: collision-episode rate at scale 3, sift vs sift_nosupport (paired over seeds).
Secondary: sift vs adaptive; cost per episode; false-certificate rate; success; intervention rate.
"""
import argparse
import json
import os
import time
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

from safenav.env import ENV_VARIANTS, PointNavEnv
from safenav.evaluate import load_run, shifted_config
from safenav.filters import make_filter
from safenav.sift import SIFTFilter
from safenav.wrappers import SafetyFilterWrapper

WARMUP_SEED_BASE, EVAL_SEED_BASE = 5_000_000, 6_000_000


class RecordingSIFT(SIFTFilter):
    def __call__(self, *a, **k):
        act, info = super().__call__(*a, **k)
        self.last_info = info
        return act, info


def make_filt(method, cfg, seed):
    if method in ("sift", "sift_nosupport"):
        return RecordingSIFT(cfg.dt, cfg.a_max, cfg.d_max, cfg.delta_max, cfg.xi_bar, gamma=0.5, kappa=0.5,
                             arena=cfg.arena, support=method == "sift", seed=seed)
    return make_filter(method, cfg, gamma=0.5, kappa=0.5)


def episode(env, agent, env_seed):
    torch.manual_seed(env_seed)
    obs, _ = env.reset(seed=env_seed)
    r = dict(ret=0.0, cost=0.0, steps=0, interventions=0, certified=0, false_cert=0, infeasible=0, success=False)
    done = False
    while not done:
        obs, rew, term, trunc, info = env.step(agent.act(obs, deterministic=False))
        done = term or trunc
        last = getattr(env.safety_filter, "last_info", None)
        r["ret"] += rew
        r["cost"] += info["cost"]
        r["steps"] += 1
        r["interventions"] += int(info["intervened"])
        r["infeasible"] += int(info["filter_fail"])
        r["success"] |= info["success"]
        if last is None:  # analytic-margin filter: every feasible step is certified
            certified = not info["filter_fail"]
        else:
            certified = last["sift_active"] and last["self_consistent"] and not info["filter_fail"]
        r["certified"] += int(certified)
        r["false_cert"] += int(certified and info["cost"] > 0)
    return r


def cell(policy_run, method, seed, scale, warmup, n_eval):
    torch.set_num_threads(1)
    t0 = time.time()
    agent, _, nominal = load_run(policy_run)
    cfg = replace(nominal, **ENV_VARIANTS["gain"])
    filt = make_filt(method, cfg, seed)
    env = SafetyFilterWrapper(PointNavEnv(cfg), filt)
    warm, i = [], 0
    while sum(w["steps"] for w in warm) < warmup:
        warm.append(episode(env, agent, WARMUP_SEED_BASE + seed * 10_000 + i))
        i += 1
    rm = getattr(filt, "residual_model", None)
    if rm is not None:
        rm.frozen = True
    stress_env = SafetyFilterWrapper(PointNavEnv(shifted_config(cfg, "uniform", scale, -1)), filt)
    ev = pd.DataFrame([episode(stress_env, agent, EVAL_SEED_BASE + seed * 10_000 + i) for i in range(n_eval)])
    steps = ev.steps.sum()
    return dict(method=method, seed=seed, scale=scale, warmup_steps=warmup, eval_episodes=n_eval, eval_steps=int(steps),
                model_ready=bool(rm.ready) if rm is not None else None,
                beta=float(rm.beta) if rm is not None else None,
                collision_rate=(ev.cost > 0).mean(), cost_mean=ev.cost.mean(), success_rate=ev.success.mean(),
                return_mean=ev.ret.mean(), intervention_rate=ev.interventions.sum() / steps,
                false_certificate_rate=ev.false_cert.sum() / max(1, ev.certified.sum()),
                infeasible_rate=ev.infeasible.sum() / steps, wall_seconds=time.time() - t0)


def _star(job):
    return cell(*job)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy-run", default="runs/neurips_20261025_corrected_e1_policy/sac/seed0")
    ap.add_argument("--methods", nargs="+", default=["sift", "sift_nosupport", "adaptive"])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--scale", type=float, default=3.0)
    ap.add_argument("--warmup", type=int, default=10_000)
    ap.add_argument("--eval", type=int, default=500)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if os.path.exists(os.path.join(args.out, "per_seed.csv")):
        ap.error("output exists; use a new path")
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "protocol.json"), "w") as f:
        json.dump(dict(vars(args), env="gain (shift_scale 1.5)", gamma=0.5, kappa=0.5,
                       primary="collision_rate at scale 3, sift vs sift_nosupport",
                       secondary=["sift vs adaptive", "cost_mean", "false_certificate_rate", "success_rate",
                                  "intervention_rate"], test="paired t over seeds, Holm over sift comparisons",
                       warmup_seed_base=WARMUP_SEED_BASE, eval_seed_base=EVAL_SEED_BASE), f, indent=2)
    jobs = [(args.policy_run, m, s, args.scale, args.warmup, args.eval) for s in args.seeds for m in args.methods]
    part = os.path.join(args.out, "per_seed.partial.csv")
    rows = []
    with Pool(args.workers) as pool:
        for row in pool.imap_unordered(_star, jobs):
            rows.append(row)
            pd.DataFrame(rows).to_csv(part, index=False)
            print(f"done {row['method']} seed={row['seed']} coll={row['collision_rate']:.3f} cost={row['cost_mean']:.2f} "
                  f"succ={row['success_rate']:.2f} ready={row['model_ready']}", flush=True)
    pd.DataFrame(rows).sort_values(["seed", "method"]).to_csv(os.path.join(args.out, "per_seed.csv"), index=False)
    print(f"wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
