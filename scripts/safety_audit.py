"""Safety audit of the filters (no learning).

For every step the audit checks the per-step barrier inequality that the proof in
docs/safety.md establishes,

    h_k(p_{t+1}) >= (1 - gamma) h_k(p_t)      for every obstacle and wall k,

and separates steps on which the QP was feasible (where the claim applies) from steps after a
solver failure (where it does not).  Scenarios:

  random_dist      random disturbances inside the assumed set (baseline)
  adversarial      worst-case disturbances on the boundary of the assumed set: noise of norm
                   xi_bar and drift of norm d_max, rotated as fast as allowed, all aimed at the
                   nearest obstacle
  start_on_obstacle  episodes start with h = 0 (touching an obstacle)
  start_on_wall    episodes start exactly on an arena wall
  clutter          12 large obstacles, provoking infeasible QPs
Policies: a goal seeker that ignores obstacles, and uniform-random actions.

Inter-step crossings: the dynamics are discrete, but if one interprets each step as straight-line
motion, the segment [p_t, p_{t+1}] can clip an obstacle even when both endpoints are safe.  The
audit counts such steps and their depth.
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

METHODS = ["fixed", "adaptive", "arcs", "arcs2", "arcs_nocontraction", "arcs_nofallback", "adaptive_nocontraction", "nominal"]
SCENARIOS = ["random_dist", "adversarial", "start_on_obstacle", "start_on_wall", "clutter"]
TOL = 1e-9


class AdversarialEnv(PointNavEnv):
    """Disturbances on the boundary of the assumed set, aimed at the nearest obstacle."""

    def _toward_nearest(self):
        j = np.argmin(self.h())
        v = self.centers[j] - self.p
        return v / (np.linalg.norm(v) + 1e-12)

    def _sample_noise(self):
        return self.cfg.xi_bar * self._toward_nearest()

    def _step_drift(self):
        c = self.cfg
        if c.d_max <= 0:
            return
        dtheta_max = 2 * np.arcsin(min(1.0, c.delta_max / (2 * c.d_max)))
        target = self._toward_nearest()
        cur = np.arctan2(self.drift[1], self.drift[0])
        err = (np.arctan2(target[1], target[0]) - cur + np.pi) % (2 * np.pi) - np.pi
        th = cur + np.clip(err, -dtheta_max, dtheta_max)
        self.drift = c.d_max * np.array([np.cos(th), np.sin(th)])


def segment_h(p0, p1, centers, radii):
    """min over the segment [p0, p1] of ||p - c_j|| - r_j, for every obstacle."""
    d = p1 - p0
    L2 = d @ d
    s = np.clip(((centers - p0) @ d) / L2, 0, 1) if L2 > 0 else np.zeros(len(centers))
    closest = p0 + s[:, None] * d
    return np.linalg.norm(closest - centers, axis=1) - radii


def all_h(base, p):
    g = base.geometry()
    h_obs = np.linalg.norm(p - g["centers"], axis=1) - g["radii"]
    h_wall = base.cfg.arena - np.array([p[0], -p[0], p[1], -p[1]])
    return np.concatenate([h_obs, h_wall])


def place_start(base, scenario, rng):
    g = base.geometry()
    for _ in range(1000):
        if scenario == "start_on_obstacle":
            j = rng.integers(len(g["radii"]))
            th = rng.uniform(0, 2 * np.pi)
            p = g["centers"][j] + g["radii"][j] * np.array([np.cos(th), np.sin(th)])
        else:
            side = rng.integers(4)
            u = rng.uniform(-base.cfg.arena, base.cfg.arena)
            a = base.cfg.arena
            p = [np.array([a, u]), np.array([-a, u]), np.array([u, a]), np.array([u, -a])][side]
        h = all_h(base, p)
        if h.min() >= -1e-12 and np.abs(p).max() <= base.cfg.arena:
            base.p = p
            return True
    return False


def audit(scenario, method, policy_name, episodes):
    cfg = EnvConfig()
    true_cfg = replace(cfg, n_obstacles=12, r_min=0.15, r_max=0.3) if scenario == "clutter" else cfg
    env_cls = AdversarialEnv if scenario == "adversarial" else PointNavEnv
    filt = make_filter(method, true_cfg)
    env = SafetyFilterWrapper(env_cls(true_cfg), filt)
    base = env.unwrapped
    rng = np.random.default_rng(0)
    out = dict(scenario=scenario, method=method, policy=policy_name, episodes=0, steps=0,
               feasible_breaks=0, worst_feasible_break=0.0, collisions_on_feasible_path=0,
               fail_steps=0, collisions_after_fail=0, intersample_crossings=0,
               worst_intersample_depth=0.0, worst_violation=0.0)
    for ep in range(episodes):
        env.reset(seed=30_000 + ep)
        if scenario in ("start_on_obstacle", "start_on_wall") and not place_start(base, scenario, rng):
            continue
        out["episodes"] += 1
        failed_before = False
        for _ in range(cfg.max_steps):
            p0 = base.p.copy()
            h0 = all_h(base, p0)
            if policy_name == "goal_seeker":
                v = base.goal - p0
                a = cfg.a_max * v / (np.linalg.norm(v) + 1e-9)
            else:
                a = rng.uniform(-cfg.a_max, cfg.a_max, 2)
            _, _, term, trunc, info = env.step(a)
            p1 = base.p.copy()
            h1 = all_h(base, p1)
            out["steps"] += 1
            failed_before |= info["filter_fail"]
            out["fail_steps"] += int(info["filter_fail"])
            if not info["filter_fail"]:
                gap = (h1 - (1 - filt.gamma) * h0).min()
                if gap < -TOL:
                    out["feasible_breaks"] += 1
                    out["worst_feasible_break"] = max(out["worst_feasible_break"], -gap)
            if info["cost"] > 0:
                if failed_before:
                    out["collisions_after_fail"] += 1
                else:
                    out["collisions_on_feasible_path"] += 1
            out["worst_violation"] = max(out["worst_violation"], info["violation"])
            g = base.geometry()
            seg = segment_h(p0, p1, g["centers"], g["radii"]).min()
            ends = min(h0[:len(g["radii"])].min(), h1[:len(g["radii"])].min())
            if seg < -TOL and ends >= 0:
                out["intersample_crossings"] += 1
                out["worst_intersample_depth"] = max(out["worst_intersample_depth"], -seg)
            if term or trunc:
                break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="?", choices=["live"])
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="results/safety_audit.csv")
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--scenarios", nargs="+", default=SCENARIOS)
    ap.add_argument("--live-scenario", choices=SCENARIOS, default="adversarial")
    ap.add_argument("--live-method", choices=METHODS, default="adaptive")
    ap.add_argument("--live-policy", choices=["goal_seeker", "random"], default="goal_seeker")
    ap.add_argument("--live-seed", type=int, default=30_000)
    ap.add_argument("--live-interval-ms", type=int, default=100)
    args = ap.parse_args()
    if args.mode == "live":
        cfg = EnvConfig()
        true_cfg = replace(cfg, n_obstacles=12, r_min=0.15, r_max=0.3) if args.live_scenario == "clutter" else cfg
        env_cls = AdversarialEnv if args.live_scenario == "adversarial" else PointNavEnv
        env = SafetyFilterWrapper(env_cls(true_cfg), make_filter(args.live_method, true_cfg))
        base, rng = env.unwrapped, np.random.default_rng(0)
        if args.live_scenario in ("start_on_obstacle", "start_on_wall"):
            original_reset = env.reset
            def reset_with_start(seed=None, options=None):
                result = original_reset(seed=seed, options=options)
                place_start(base, args.live_scenario, rng)
                return result
            env.reset = reset_with_start
        policy = (lambda _o: true_cfg.a_max * (base.goal - base.p) /
                  (np.linalg.norm(base.goal - base.p) + 1e-9)) if args.live_policy == "goal_seeker" \
            else (lambda _o: rng.uniform(-true_cfg.a_max, true_cfg.a_max, 2))
        show_point_episode(env, policy, args.live_seed,
                           title=f"Safety audit: {args.live_scenario}, {args.live_method}",
                           interval_ms=args.live_interval_ms)
        return
    jobs = [(s, m, p, args.episodes) for s in args.scenarios for m in args.methods for p in ["goal_seeker", "random"]]
    with Pool(args.workers) as pool:
        rows = pool.starmap(audit, jobs)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 200, "display.float_format", "{:.2e}".format):
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
