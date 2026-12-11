"""Closed-loop safety value of the support term under a tight risk budget (designed gain mismatch).

Question: when the learned certificate margin is the *only* buffer against collision, does the
support-aware margin (SIFT) prevent failures that the global-MLP margin (SIFT without the support
term) lets through?

Design (fixed before any outcome was seen):
  * environment  E1 ``gain`` variant: executed velocity is 1.5 a, so the model error depends on a
  * policy       the frozen unfiltered SAC policy used by E1, sampled stochastically
  * filters      ``sift`` (support-aware margin) vs ``sift_nosupport`` (global MLP margin);
                 identical code, seeds, splits and refit schedule; only beta is forced to 0
  * budget       gamma = 1.0 (tight): the barrier certificate claims h(p_{t+1}) >= 0 at every step,
                 so the learned margin is the only buffer and every certificate miss can be a
                 collision.  gamma = 0.5 (the paper's default) is the secondary, slack setting.
  * protocol     per seed: ``warmup`` executed steps (10,000) in which the filter learns online from executed
                 transitions only (shielded data), then the residual model is frozen and
                 ``eval`` (500) fresh episodes are scored.  Environment layouts and the policy's sampling
                 seed are shared across methods episode by episode (paired design).
Primary endpoint: mean cost (collision steps) per evaluation episode at gamma = 1.0.
Secondary: false-certificate rate (certified step whose next state collides), certificate
miss rate (||e - f_hat|| > margin on the executed action), collision-episode rate, return,
intervention rate.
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
from safenav.evaluate import load_run
from safenav.sift import SIFTFilter
from safenav.wrappers import SafetyFilterWrapper

WARMUP_SEED_BASE, EVAL_SEED_BASE = 3_000_000, 4_000_000


class RecordingSIFT(SIFTFilter):
    """SIFTFilter that keeps its last info dict, so the loop can read certification status."""

    def __call__(self, *a, **k):
        act, info = super().__call__(*a, **k)
        self.last_info = info
        return act, info


def make(method, cfg, gamma, seed):
    filt = RecordingSIFT(cfg.dt, cfg.a_max, cfg.d_max, cfg.delta_max, cfg.xi_bar, gamma=gamma,
                         arena=cfg.arena, support=method == "sift", seed=seed)
    return SafetyFilterWrapper(PointNavEnv(cfg), filt), filt


def episode(env, agent, env_seed):
    torch.manual_seed(env_seed)  # same policy sampling stream for every method
    obs, _ = env.reset(seed=env_seed)
    r = dict(ret=0.0, cost=0.0, steps=0, interventions=0, cert_miss=0, certified=0,
             false_cert=0, uncertified=0, infeasible=0, sift_active=0, success=False, margin=0.0)
    done = False
    while not done:
        obs, rew, term, trunc, info = env.step(agent.act(obs, deterministic=False))
        done = term or trunc
        last = env.safety_filter.last_info
        r["ret"] += rew
        r["cost"] += info["cost"]
        r["steps"] += 1
        r["interventions"] += int(info["intervened"])
        r["cert_miss"] += int(info["cert_fail"])
        r["infeasible"] += int(info["filter_fail"])
        r["margin"] += info["margin"]
        r["success"] |= info["success"]
        active, consistent = last["sift_active"], last["self_consistent"]
        r["sift_active"] += int(active)
        certified = active and consistent and not info["filter_fail"]
        r["certified"] += int(certified)
        r["uncertified"] += int(active and not certified)
        r["false_cert"] += int(certified and info["cost"] > 0)
    return r


def cell(policy_run, gamma, method, seed, warmup, n_eval):
    torch.set_num_threads(1)
    t0 = time.time()
    agent, _, nominal = load_run(policy_run)
    cfg = replace(nominal, **ENV_VARIANTS["gain"])
    env, filt = make(method, cfg, gamma, seed)
    warm, i = [], 0
    while sum(w["steps"] for w in warm) < warmup:  # warm-up length is in executed steps
        warm.append(episode(env, agent, WARMUP_SEED_BASE + seed * 10_000 + i))
        i += 1
    rm = filt.residual_model
    ready = bool(rm.ready)
    rm.frozen = True
    ev = pd.DataFrame([episode(env, agent, EVAL_SEED_BASE + seed * 10_000 + i) for i in range(n_eval)])
    steps = ev.steps.sum()
    return dict(gamma=gamma, method=method, seed=seed, warmup_steps=warmup, warmup_episodes=len(warm), eval_episodes=n_eval,
                eval_steps=int(ev.steps.sum()),
                model_ready=ready, n_fits=int(rm.n_fits), beta=float(rm.beta), q=float(rm.q),
                warmup_cost=float(np.mean([w["cost"] for w in warm])),
                return_mean=ev.ret.mean(), cost_mean=ev.cost.mean(),
                cost_episode_rate=(ev.cost > 0).mean(), success_rate=ev.success.mean(),
                intervention_rate=ev.interventions.sum() / steps,
                cert_miss_rate=ev.cert_miss.sum() / steps,
                false_certificate_rate=ev.false_cert.sum() / max(1, ev.certified.sum()),
                uncertified_rate=ev.uncertified.sum() / max(1, ev.sift_active.sum()),
                infeasible_rate=ev.infeasible.sum() / steps,
                mean_margin=ev.margin.sum() / steps, sift_active_frac=ev.sift_active.sum() / steps,
                wall_seconds=time.time() - t0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy-run", default="runs/neurips_20261025_corrected_e1_policy/sac/seed0")
    ap.add_argument("--gammas", type=float, nargs="+", default=[1.0, 0.5])
    ap.add_argument("--methods", nargs="+", default=["sift", "sift_nosupport"])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--warmup", type=int, default=10_000, help="warm-up executed steps")
    ap.add_argument("--eval", type=int, default=500, help="evaluation episodes")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if os.path.exists(os.path.join(args.out, "per_seed.csv")):
        ap.error("output exists; use a new path")
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "protocol.json"), "w") as f:
        json.dump(dict(vars(args), env="gain (shift_scale 1.5)", primary="cost_mean at gamma=1.0, sift vs sift_nosupport",
                       secondary=["false_certificate_rate", "cert_miss_rate", "cost_episode_rate", "return_mean",
                                  "intervention_rate"], test="paired t over seeds, Holm within gamma",
                       warmup_seed_base=WARMUP_SEED_BASE, eval_seed_base=EVAL_SEED_BASE), f, indent=2)
    jobs = [(args.policy_run, g, m, s, args.warmup, args.eval)
            for g in args.gammas for s in args.seeds for m in args.methods]
    part = os.path.join(args.out, "per_seed.partial.csv")
    rows = []
    with Pool(args.workers) as pool:
        for row in pool.imap_unordered(_star, jobs):
            rows.append(row)
            pd.DataFrame(rows).to_csv(part, index=False)
            print(f"done gamma={row['gamma']} {row['method']} seed={row['seed']} cost={row['cost_mean']:.2f} "
                  f"false_cert={row['false_certificate_rate']:.4f} miss={row['cert_miss_rate']:.4f} "
                  f"beta={row['beta']} ready={row['model_ready']}", flush=True)
    pd.DataFrame(rows).sort_values(["gamma", "seed", "method"]).to_csv(os.path.join(args.out, "per_seed.csv"), index=False)
    print(f"wrote {len(rows)} rows to {args.out}")


def _star(job):
    return cell(*job)


if __name__ == "__main__":
    main()
