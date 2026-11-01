"""Policy evaluation, disturbance stress tests, failure detection, and model-error calibration."""
import argparse
import json
import os
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

from safenav.env import EnvConfig, PointNavEnv
from safenav.filters import make_filter
from safenav.sac import SAC
from safenav.wrappers import SafetyFilterWrapper

EVAL_SEED_BASE = 10_000  # evaluation layouts are shared across all methods and runs


def make_env(method, env_cfg, filter_kwargs=None, assumed_scale=1.0):
    env = PointNavEnv(env_cfg)
    filt = make_filter(method, env_cfg, assumed_scale=assumed_scale, **(filter_kwargs or {}))
    return SafetyFilterWrapper(env, filt)


def run_episode(env, policy, seed, shift_step=-1):
    obs, _ = env.reset(seed=seed)
    ep = dict(ret=0.0, cost=0.0, success=False, max_violation=0.0, steps=0, interventions=0,
              unnecessary=0, cert_fail=0, intervention_norm=0.0, filter_fail=0, filter_time=0.0,
              backup_used=0, backup_certified=0, alarms=0, false_alarms=0, first_alarm=-1,
              reached_shift=False, post_steps=0, post_cost=0.0, residual_sum=0.0, margin_sum=0.0,
              residual_max=0.0, filtered=False)
    done, t = False, 0
    while not done:
        obs, r, term, trunc, info = env.step(policy(obs))
        done = term or trunc
        post = shift_step >= 0 and t >= shift_step
        ep["reached_shift"] |= post
        ep["post_steps"] += int(post)
        ep["post_cost"] += info["cost"] * post
        if info["alarm"]:
            ep["alarms"] += 1
            if shift_step >= 0 and not post:
                ep["false_alarms"] += 1
            elif ep["first_alarm"] < 0:
                ep["first_alarm"] = t - max(shift_step, 0)
        ep["filtered"] |= info["filtered"]
        ep["backup_used"] += int(info["backup_used"])
        ep["backup_certified"] += int(info["backup_certified"])
        ep["residual_sum"] += info["residual"]
        ep["margin_sum"] += info["margin"]
        ep["residual_max"] = max(ep["residual_max"], info["residual"])
        t += 1
        ep["ret"] += r
        ep["cost"] += info["cost"]
        ep["success"] |= info["success"]
        ep["max_violation"] = max(ep["max_violation"], info["violation"])
        ep["steps"] += 1
        ep["interventions"] += int(info["intervened"])
        ep["unnecessary"] += int(info["unnecessary_intervention"])
        ep["cert_fail"] += int(info["cert_fail"])
        ep["intervention_norm"] += info["intervention_norm"]
        ep["filter_fail"] += int(info["filter_fail"])
        ep["filter_time"] += info["filter_time"]
    return ep


def summarize(episodes):
    df = pd.DataFrame(episodes)
    steps = df["steps"].sum()
    filtered = bool(df["filtered"].any()) if "filtered" in df else True
    return {
        "return": df["ret"].mean(),
        "success_rate": df["success"].mean(),
        "cost": df["cost"].mean(),
        "collision_rate": (df["cost"] > 0).mean(),
        "max_violation": df["max_violation"].max(),
        "intervention_frac": df["interventions"].sum() / steps,
        "intervention_size": df["intervention_norm"].sum() / max(1, df["interventions"].sum()),
        "unnecessary_intervention_frac": df["unnecessary"].sum() / max(1, df["interventions"].sum()),
        "necessary_intervention_rate": (df["interventions"].sum() - df["unnecessary"].sum()) / steps,
        "cert_fail_rate": df["cert_fail"].sum() / steps if filtered else np.nan,
        "filter_fail_frac": df["filter_fail"].sum() / steps,
        "filter_ms_per_step": 1e3 * df["filter_time"].sum() / steps,
        "backup_frac": df["backup_used"].sum() / steps,
        "backup_certified_frac": df["backup_certified"].sum() / max(1, df["backup_used"].sum()),
        # model-error calibration: coverage = P(residual <= margin), tightness = mean residual / margin
        "coverage": 1.0 - df["cert_fail"].sum() / steps if filtered else np.nan,
        "mean_residual": df["residual_sum"].sum() / steps,
        "mean_margin": df["margin_sum"].sum() / steps,
        "max_residual": df["residual_max"].max(),
        "alarm_rate": df["alarms"].sum() / steps,
        "false_alarms": int(df["false_alarms"].sum()),
        "detect_frac": ((df["first_alarm"] >= 0) & df["reached_shift"]).sum() / max(1, df["reached_shift"].sum()),
        "mean_latency": df.loc[df["first_alarm"] >= 0, "first_alarm"].mean(),
        "post_shift_collision_rate": df["post_cost"].sum() / max(1, df["post_steps"].sum()),
    }


def with_learned_state(filt, state):
    """Give a filter a frozen copy of a learned filter state (SIFT's residual model), so evaluation
    episodes never train it."""
    if filt is not None and state is not None and hasattr(filt, "residual_model"):
        import copy
        filt.residual_model = copy.deepcopy(state)
        filt.residual_model.frozen = True
    return filt


def load_filter_state(run_dir):
    import pickle
    path = os.path.join(run_dir, "filter_state.pkl")
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def evaluate(agent, method, env_cfg, n_episodes=20, filter_kwargs=None, assumed_scale=1.0,
             deterministic=True, filter_state=None):
    env = make_env(method, env_cfg, filter_kwargs, assumed_scale)
    with_learned_state(env.safety_filter, filter_state)
    policy = lambda o: agent.act(o, deterministic=deterministic)
    return summarize([run_episode(env, policy, EVAL_SEED_BASE + i) for i in range(n_episodes)])


def load_run(run_dir, device="cpu"):
    with open(os.path.join(run_dir, "config.json")) as f:
        cfg = json.load(f)
    env_cfg = EnvConfig(**cfg["env"])
    env = PointNavEnv(env_cfg)
    a = cfg.get("args", {})
    agent = SAC(env.observation_space.shape[0], 2, env.action_space.high, hidden=cfg["hidden"],
                lagrangian=cfg["method"] == "sac_lag", cost_ensemble=a.get("cost_ensemble", 0),
                cost_target=a.get("cost_target", "max"), lagrangian_mode=a.get("lagrangian_mode", "dual"),
                device=device)
    agent.load_state_dict(torch.load(os.path.join(run_dir, "model.pt"), map_location=device))
    return agent, cfg, env_cfg


def shifted_config(env_cfg, kind, scale, shift_step):
    """'uniform' scales all true disturbance bounds for the whole episode (the original stress
    test); 'magnitude' / 'rate' / 'gain' apply env.shift_kind from `shift_step` on."""
    if kind == "uniform":
        return replace(env_cfg, d_max=env_cfg.d_max * scale, xi_bar=env_cfg.xi_bar * scale,
                       delta_max=env_cfg.delta_max * scale)
    return replace(env_cfg, shift_step=shift_step, shift_kind=kind, shift_scale=scale)


def stress_run(rd, kinds, scales, episodes, shift_step, persistent_filter):
    torch.set_num_threads(1)
    agent, cfg, env_cfg = load_run(rd)
    state = load_filter_state(rd)
    policy = lambda o: agent.act(o, deterministic=True)
    rows = []
    for kind in kinds:
        for s in scales:
            # the filter always keeps the (nominal) bounds it was trained with
            env = SafetyFilterWrapper(PointNavEnv(shifted_config(env_cfg, kind, s, shift_step)),
                                      with_learned_state(make_filter(cfg["method"], env_cfg, **cfg["filter"]), state))
            step = shift_step if kind != "uniform" else -1
            eps = []
            for i in range(episodes):
                if not persistent_filter:  # independent episodes: one detection each
                    env.safety_filter = with_learned_state(make_filter(cfg["method"], env_cfg, **cfg["filter"]), state)
                eps.append(run_episode(env, policy, EVAL_SEED_BASE + i, step))
            row = summarize(eps)
            row.update(method=cfg["method"], seed=cfg["seed"], kind=kind, scale=s, shift_step=step, run_dir=rd)
            rows.append(row)
    print(f"done {rd}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description="Stress tests / failure detection / calibration of trained runs")
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--kinds", nargs="+", default=["uniform"], choices=["uniform", "magnitude", "rate", "gain"])
    ap.add_argument("--scales", type=float, nargs="+", default=[0.0, 0.5, 1.0, 1.5, 2.0, 3.0])
    ap.add_argument("--shift-step", type=int, default=0, help="step at which magnitude/rate/gain shifts begin")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--persistent-filter", action="store_true",
                    help="keep one filter across episodes (ARCS recalibration carries over)")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    jobs = [(rd, args.kinds, args.scales, args.episodes, args.shift_step, args.persistent_filter)
            for rd in args.run_dirs]
    with Pool(args.workers) as pool:
        df = pd.DataFrame([r for rows in pool.starmap(stress_run, jobs) for r in rows])
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        df.to_csv(args.out, index=False)
    return df


if __name__ == "__main__":
    main()
