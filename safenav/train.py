"""Train SAC (optionally filtered or Lagrangian) on the point-navigation CMDP.

Methods:
  sac                 unmodified SAC
  sac_lag             SAC-Lagrangian (constrained-RL baseline)
  fixed               SAC + fixed worst-case-margin filter
  adaptive            SAC + adaptive contraction-informed filter
  arcs                SAC + ARCS: contraction filter + certificate monitor, recalibration, fallback
  arcs_nocontraction  ablation: ARCS with the worst-case observer bound instead of the tube
  arcs_nofallback     ablation: ARCS monitor + recalibration, no conservative fallback mode
  sift                SAC + SIFT: learned residual model + support-aware conformal margin (safenav/sift.py)
  sift_nosupport      ablation: SIFT with a global conformal margin (beta = 0)
  arcs2               ARCS v2: recalibrate only on certificate failure, decay the inflation when alarm-free
  arcs_sift           ARCS + SIFT: SIFT predictor calibrated online by adaptive conformal inference + backup
  ens_shield          baseline: deep-ensemble residual model, conformalised disagreement margin
  adaptive_nocontraction  ablation: same observer, worst-case margin 2 d_max + xi_bar (no contraction bound)
  adaptive_empirical  ablation: drift compensation + empirical margin (no contraction bound)
  empirical           ablation: empirical margin only (no compensation, no contraction bound)
  nominal             ablation: filter with zero margin
"""
import argparse
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch

import pickle
from dataclasses import replace

from safenav.env import ENV_VARIANTS, EnvConfig, PointNavEnv
from safenav.evaluate import evaluate, make_env
from safenav.sac import SAC, ReplayBuffer

class TransitionLog:
    """Every training transition, for offline analysis only (never fed back into learning):
    proposed vs executed action, intervention size, the filter's predicted next position, the
    observed next position, and the dynamics-model residual."""

    FIELDS = {"step": ((), np.int32), "episode": ((), np.int32), "obs": (None, np.float32),
              "position": ((2,), np.float32), "proposed_action": ((2,), np.float32),
              "executed_action": ((2,), np.float32), "intervention_norm": ((), np.float32),
              "predicted_next": ((2,), np.float32), "observed_next": ((2,), np.float32),
              "residual": ((2,), np.float32), "margin": ((), np.float32), "cost": ((), np.float32),
              "intervened": ((), bool), "cert_fail": ((), bool), "unnecessary": ((), bool),
              "boundary_clipped": ((), bool)}

    def __init__(self, n, obs_dim):
        self.n = 0
        self.data = {k: np.zeros((n,) + ((obs_dim,) if shape is None else shape), dtype)
                     for k, (shape, dtype) in self.FIELDS.items()}

    def add(self, step, episode, obs, info):
        i, d = self.n, self.data
        d["step"][i], d["episode"][i], d["obs"][i] = step, episode, obs
        d["position"][i], d["proposed_action"][i] = info["state_position"], info["proposed_action"]
        d["executed_action"][i], d["intervention_norm"][i] = info["executed_action"], info["intervention_norm"]
        d["predicted_next"][i], d["observed_next"][i] = info["predicted_next"], info["observed_next"]
        d["residual"][i], d["margin"][i], d["cost"][i] = info["residual_vec"], info["margin"], info["cost"]
        d["intervened"][i], d["cert_fail"][i] = info["intervened"], info["cert_fail"]
        d["unnecessary"][i], d["boundary_clipped"][i] = info["unnecessary_intervention"], info["boundary_clipped"]
        self.n += 1

    def save(self, path):
        np.savez_compressed(path, **{k: v[:self.n] for k, v in self.data.items()})


METHODS = ["sac", "sac_lag", "fixed", "adaptive", "arcs", "arcs_nocontraction", "arcs_nofallback",
           "adaptive_nocontraction", "adaptive_empirical", "empirical", "nominal", "sift", "sift_nosupport", "arcs2", "arcs_sift",
           "ens_shield"]


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=METHODS, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=60_000)
    ap.add_argument("--start-steps", type=int, default=3_000, help="uniform-random exploration steps")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--eval-every", type=int, default=5_000)
    ap.add_argument("--eval-episodes", type=int, default=20)
    ap.add_argument("--cost-limit", type=float, default=2.0, help="sac_lag episodic cost budget")
    ap.add_argument("--lambda-lr", type=float, default=0.005, help="sac_lag dual step size")
    ap.add_argument("--lambda-max", type=float, default=float("inf"), help="sac_lag multiplier cap (inf = none)")
    ap.add_argument("--lambda-window", type=int, default=10, help="episodes averaged per dual step")
    ap.add_argument("--cost-target", choices=["max", "mean", "ucb"], default="max",
                    help="sac_lag: combine cost critics by max (pessimistic), mean, or mean + kappa std (ucb)")
    ap.add_argument("--lagrangian-mode", choices=["dual", "pid"], default="dual",
                    help="sac_lag multiplier update: dual ascent or PID Lagrangian (Stooke et al., 2020)")
    ap.add_argument("--cost-ensemble", type=int, default=0, help="sac_lag: cost-critic ensemble size (0 = twin)")
    ap.add_argument("--gamma-cbf", type=float, default=0.5)
    ap.add_argument("--kappa", type=float, default=0.5, help="drift observer gain")
    ap.add_argument("--assumed-scale", type=float, default=1.0,
                    help="scale of disturbance bounds assumed by the filter (misspecification)")
    ap.add_argument("--dist-scale", type=float, default=1.0, help="scale of true disturbance bounds")
    ap.add_argument("--env-variant", choices=list(ENV_VARIANTS), default="nominal",
                    help="model-error structure of the true dynamics (filters keep their nominal assumptions)")
    ap.add_argument("--out", default="runs/pilot")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--live", action="store_true",
                    help="after training, open one live deterministic evaluation episode (desktop only)")
    ap.add_argument("--live-interval-ms", type=int, default=100)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(1)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    base = EnvConfig()
    env_cfg = EnvConfig(d_max=base.d_max * args.dist_scale, xi_bar=base.xi_bar * args.dist_scale,
                        delta_max=base.delta_max * args.dist_scale)
    env_cfg = replace(env_cfg, **ENV_VARIANTS[args.env_variant])
    filter_kwargs = {"gamma": args.gamma_cbf, "kappa": args.kappa}
    env = make_env(args.method, env_cfg, filter_kwargs, args.assumed_scale)
    obs_dim = env.observation_space.shape[0]

    agent = SAC(obs_dim, 2, env.action_space.high, lr=args.lr, hidden=args.hidden,
                lagrangian=args.method == "sac_lag", cost_limit=args.cost_limit, lambda_lr=args.lambda_lr,
                lambda_max=args.lambda_max, lambda_window=args.lambda_window, cost_target=args.cost_target,
                lagrangian_mode=args.lagrangian_mode, cost_ensemble=args.cost_ensemble,
                device=args.device)
    buf = ReplayBuffer(obs_dim, 2, args.steps)
    tlog = TransitionLog(args.steps, obs_dim)

    run_dir = os.path.join(args.out, args.method, f"seed{args.seed}")
    os.makedirs(run_dir, exist_ok=True)
    config = {"method": args.method, "seed": args.seed, "hidden": args.hidden, "args": vars(args),
              "env": env_cfg.to_dict(), "filter": dict(filter_kwargs, assumed_scale=args.assumed_scale)}
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    train_rows, eval_rows = [], []
    ep_seed = args.seed * 1_000_000
    obs, _ = env.reset(seed=ep_seed)
    ep = dict(ret=0.0, cost=0.0, len=0, interv=0, unnec=0, cert=0, interv_norm=0.0, fail=0, ftime=0.0, viol=0.0)
    cum_cost, n_episodes, t0 = 0.0, 0, time.time()
    stats = {}

    for t in range(1, args.steps + 1):
        a = env.action_space.sample() if t <= args.start_steps else agent.act(obs)
        obs2, r, term, trunc, info = env.step(a)
        # learn from the action that was actually executed
        buf.add(obs, info["executed_action"], r, info["cost"], obs2, float(term))
        tlog.add(t, n_episodes, obs, info)
        obs = obs2

        ep["ret"] += r
        ep["cost"] += info["cost"]
        ep["len"] += 1
        ep["interv"] += int(info["intervened"])
        ep["unnec"] += int(info["unnecessary_intervention"])
        ep["cert"] += int(info["cert_fail"])
        ep["interv_norm"] += info["intervention_norm"]
        ep["fail"] += int(info["filter_fail"])
        ep["ftime"] += info["filter_time"]
        ep["viol"] = max(ep["viol"], info["violation"])

        if t > args.start_steps:
            stats = agent.update(buf.sample(args.batch, agent.device))

        if term or trunc:
            cum_cost += ep["cost"]
            n_episodes += 1
            if t > args.start_steps:  # random warm-up costs say nothing about the policy
                agent.update_lambda(ep["cost"])
            train_rows.append({
                "step": t, "episode": n_episodes, "return": ep["ret"], "cost": ep["cost"],
                "cum_cost": cum_cost, "success": int(info["success"]), "length": ep["len"],
                "max_violation": ep["viol"], "intervention_frac": ep["interv"] / ep["len"],
                "intervention_size": ep["interv_norm"] / max(1, ep["interv"]),
                "interventions": ep["interv"], "unnecessary_interventions": ep["unnec"],
                "cert_fails": ep["cert"],
                "filter_fail": ep["fail"], "filter_ms_per_step": 1e3 * ep["ftime"] / ep["len"],
                "lambda": getattr(agent, "lam", 0.0), "alpha": agent.alpha,
                "q_pi": stats.get("q_pi", np.nan), "qc_pi": stats.get("qc_pi", np.nan),
            })
            ep = dict(ret=0.0, cost=0.0, len=0, interv=0, unnec=0, cert=0, interv_norm=0.0, fail=0, ftime=0.0,
                      viol=0.0)
            obs, _ = env.reset(seed=ep_seed + n_episodes)

        if t % args.eval_every == 0:
            row = evaluate(agent, args.method, env_cfg, args.eval_episodes, filter_kwargs, args.assumed_scale,
                           filter_state=getattr(env.safety_filter, "residual_model", None))
            row.update(step=t, train_cum_cost=cum_cost, wall_time=time.time() - t0)
            eval_rows.append(row)
            print(f"[{args.method} s{args.seed}] step {t:>7} ret {row['return']:7.2f} "
                  f"succ {row['success_rate']:.2f} coll {row['collision_rate']:.2f} "
                  f"train_cum_cost {cum_cost:7.0f} interv {row['intervention_frac']:.2f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
            pd.DataFrame(train_rows).to_csv(os.path.join(run_dir, "train.csv"), index=False)
            pd.DataFrame(eval_rows).to_csv(os.path.join(run_dir, "eval.csv"), index=False)
            tlog.save(os.path.join(run_dir, "transitions.npz"))

    tlog.save(os.path.join(run_dir, "transitions.npz"))
    pd.DataFrame(train_rows).to_csv(os.path.join(run_dir, "train.csv"), index=False)
    pd.DataFrame(eval_rows).to_csv(os.path.join(run_dir, "eval.csv"), index=False)
    torch.save(agent.state_dict(), os.path.join(run_dir, "model.pt"))
    if hasattr(env.safety_filter, "residual_model"):  # learned filter state (SIFT)
        with open(os.path.join(run_dir, "filter_state.pkl"), "wb") as f:
            pickle.dump(env.safety_filter.residual_model, f)
    if args.live:
        from safenav.live import show_point_episode
        # A fresh evaluation environment prevents the on-policy training filter state from leaking in.
        live_env = make_env(args.method, env_cfg, filter_kwargs, args.assumed_scale)
        if hasattr(env.safety_filter, "residual_model"):
            import copy
            live_env.safety_filter.residual_model = copy.deepcopy(env.safety_filter.residual_model)
            live_env.safety_filter.residual_model.frozen = True
        show_point_episode(live_env, lambda o: agent.act(o, deterministic=True), 10_000 + args.seed,
                           title=f"{args.method}, seed {args.seed}: final learned policy",
                           interval_ms=args.live_interval_ms)
    return run_dir


if __name__ == "__main__":
    main()
