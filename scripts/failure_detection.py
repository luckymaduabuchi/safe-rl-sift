"""Failure-detection experiment: push the disturbance beyond the filters' assumptions mid-episode.

At step `--shift-step` of every episode the plant changes (env.shift_kind):
  magnitude  w is scaled up                      (violates d_max, xi_bar)
  rate       drift rotates faster than delta_max  (violates the observer's rate assumption)
  gain       actuator gain mismatch               (action-dependent error, violates the model)
Filters always assume the nominal bounds and are re-created every episode, so each episode measures
one detection.  Policies: an obstacle-ignoring goal seeker and uniform-random actions.
"""
import argparse
import os
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
import pandas as pd

from safenav.env import EnvConfig, PointNavEnv
from safenav.filters import make_filter
from safenav.wrappers import SafetyFilterWrapper
from safenav.live import show_point_episode

# "nominal" is the standard (non-robust) CBF-QP: no margin, no disturbance model
METHODS = ["nominal", "fixed", "adaptive", "arcs", "arcs2", "arcs_nofallback", "arcs_nocontraction", "adaptive_empirical"]
SHIFTS = [("magnitude", s) for s in (1.5, 2.0, 3.0, 4.0)] + [("rate", s) for s in (4.0, 10.0, 25.0)] + \
         [("gain", s) for s in (0.5, 1.5, 2.0)]


def run(kind, scale, method, policy_name, episodes, shift_step):
    nominal = EnvConfig()
    cfg = replace(nominal, shift_step=shift_step, shift_kind=kind, shift_scale=scale)
    env = SafetyFilterWrapper(PointNavEnv(cfg), None)
    base = env.unwrapped
    rng = np.random.default_rng(0)
    agg = dict(kind=kind, scale=scale, method=method, policy=policy_name, episodes=0, reached_shift=0,
               post_steps=0, false_alarms=0, detected=0, latency_sum=0, cert_fails_post=0, clipped_post=0,
               collisions_post=0, collision_eps=0, interventions_post=0, unnecessary_post=0,
               fallback_steps=0, success=0)
    for ep in range(episodes):
        env.safety_filter = make_filter(method, nominal)
        env.reset(seed=40_000 + ep)
        agg["episodes"] += 1
        first_alarm, collided = None, False
        for t in range(cfg.max_steps):
            if policy_name == "goal_seeker":
                v = base.goal - base.p
                a = cfg.a_max * v / (np.linalg.norm(v) + 1e-9)
            else:
                a = rng.uniform(-cfg.a_max, cfg.a_max, 2)
            _, _, term, trunc, info = env.step(a)
            post = t >= shift_step
            if info["alarm"]:
                if not post:
                    agg["false_alarms"] += 1
                elif first_alarm is None:
                    first_alarm = t
            if post:
                if t == shift_step:
                    agg["reached_shift"] += 1
                agg["post_steps"] += 1
                agg["clipped_post"] += int(info["boundary_clipped"])
                agg["unnecessary_post"] += int(info["unnecessary_intervention"])
                agg["cert_fails_post"] += int(info["cert_fail"])
                agg["collisions_post"] += int(info["cost"] > 0)
                agg["interventions_post"] += int(info["intervened"])
                agg["fallback_steps"] += int(info["fallback"])
                collided |= info["cost"] > 0
            if term or trunc:
                agg["success"] += int(info["success"])
                break
        agg["collision_eps"] += int(collided)
        if first_alarm is not None:
            agg["detected"] += 1
            agg["latency_sum"] += first_alarm - shift_step
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="?", choices=["live"])
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--shift-step", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="results/failure_detection.csv")
    ap.add_argument("--live-kind", choices=["magnitude", "rate", "gain"], default="gain")
    ap.add_argument("--live-scale", type=float, default=1.5)
    ap.add_argument("--live-method", choices=METHODS, default="adaptive")
    ap.add_argument("--live-policy", choices=["goal_seeker", "random"], default="goal_seeker")
    ap.add_argument("--live-seed", type=int, default=40_000)
    ap.add_argument("--live-interval-ms", type=int, default=100)
    args = ap.parse_args()
    if args.mode == "live":
        nominal = EnvConfig()
        cfg = replace(nominal, shift_step=args.shift_step, shift_kind=args.live_kind, shift_scale=args.live_scale)
        env = SafetyFilterWrapper(PointNavEnv(cfg), make_filter(args.live_method, nominal))
        base, rng = env.unwrapped, np.random.default_rng(0)
        policy = (lambda _o: cfg.a_max * (base.goal - base.p) /
                  (np.linalg.norm(base.goal - base.p) + 1e-9)) if args.live_policy == "goal_seeker" \
            else (lambda _o: rng.uniform(-cfg.a_max, cfg.a_max, 2))
        show_point_episode(env, policy, args.live_seed,
                           title=f"Failure detection: {args.live_kind} shift at step {args.shift_step}, {args.live_method}",
                           interval_ms=args.live_interval_ms)
        return
    jobs = [(k, s, m, p, args.episodes, args.shift_step) for k, s in SHIFTS for m in METHODS
            for p in ["goal_seeker", "random"]]
    with Pool(args.workers) as pool:
        df = pd.DataFrame(pool.starmap(run, jobs))
    post = df["post_steps"].clip(lower=1)
    df["cert_fail_rate"] = df["cert_fails_post"] / post
    df["collision_rate_post"] = df["collisions_post"] / post
    df["collision_ep_frac"] = df["collision_eps"] / df["episodes"]
    # only episodes still running at the shift can detect it
    df["detect_frac"] = df["detected"] / df["reached_shift"].clip(lower=1)
    df["unnecessary_frac_post"] = df["unnecessary_post"] / df["interventions_post"].clip(lower=1)
    df["mean_latency"] = df["latency_sum"] / df["detected"].clip(lower=1)
    df["intervention_frac_post"] = df["interventions_post"] / post
    df["success_rate"] = df["success"] / df["episodes"]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)
    cols = ["policy", "kind", "scale", "method", "false_alarms", "reached_shift", "detect_frac", "mean_latency",
            "cert_fail_rate", "clipped_post", "collision_rate_post", "collision_ep_frac", "intervention_frac_post",
            "unnecessary_frac_post", "success_rate"]
    with pd.option_context("display.width", 250, "display.max_rows", 300, "display.float_format", "{:.4f}".format):
        print(df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
