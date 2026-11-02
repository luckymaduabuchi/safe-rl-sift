"""Section 5, step 1: verify the filters without learning.

Drives scripted policies (a straight-line goal seeker that ignores obstacles, and uniform-random
actions) through each filter, on deterministic dynamics (scale 0) and with increasing bounded
disturbances.  Filters always assume the nominal (scale 1) bounds, so scales > 1 are misspecified.
"""
import argparse
import os
from multiprocessing import Pool
from dataclasses import replace

import numpy as np
import pandas as pd

from safenav.env import EnvConfig, PointNavEnv
from safenav.evaluate import run_episode, summarize
from safenav.filters import make_filter
from safenav.wrappers import SafetyFilterWrapper

METHODS = ["sac", "nominal", "fixed", "adaptive", "arcs", "arcs_nocontraction", "arcs_nofallback",
           "adaptive_nocontraction", "adaptive_empirical", "empirical"]

LIVE_LABELS = {
    "sac": "No filter", "nominal": "Zero margin", "fixed": "Fixed margin",
    "adaptive": "Contraction", "arcs": "ARCS", "arcs_nocontraction": "ARCS (no contraction)",
    "arcs_nofallback": "ARCS (no fallback)", "adaptive_nocontraction": "Contraction (no contraction)",
    "adaptive_empirical": "Contraction (empirical)", "empirical": "Empirical margin",
}


def run_live(policy_name="goal_seeker", scale=1.0, seed=20_001, interval_ms=100):
    """Display one simulation episode per method, advancing a real environment step each frame.

    This is deliberately separate from the aggregate 200-episode verification: it is a visual
    diagnostic and does not write or alter results/verify_filters.csv.
    """
    # Import plotting only for this opt-in mode, so batch verification remains headless-friendly.
    from safenav.live import ensure_interactive_backend
    ensure_interactive_backend()
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.patches import Circle

    nominal = EnvConfig()
    true_cfg = replace(nominal, d_max=nominal.d_max * scale, xi_bar=nominal.xi_bar * scale,
                       delta_max=nominal.delta_max * scale)
    colours = plt.get_cmap("tab10")(np.linspace(0, 1, len(METHODS)))
    episodes = []
    for i, method in enumerate(METHODS):
        env = SafetyFilterWrapper(PointNavEnv(true_cfg), make_filter(method, nominal))
        env.reset(seed=seed)
        base = env.unwrapped
        episodes.append({"method": method, "env": env, "base": base,
                         "rng": np.random.default_rng(seed), "path": [base.p.copy()],
                         "done": False, "collisions": 0, "interventions": 0,
                         "colour": colours[i]})

    fig, axes = plt.subplots(2, 5, figsize=(15, 6.5), squeeze=False)
    fig.suptitle(f"Live filter replay — {policy_name.replace('_', ' ')}, "
                 f"disturbance {scale:g}× assumed bound, seed {seed}")
    artists = []
    for ax, episode in zip(axes.flat, episodes):
        base = episode["base"]
        a = base.cfg.arena
        for center, radius in zip(base.centers, base.radii):
            ax.add_patch(Circle(center, radius + base.cfg.robot_radius, color="#d7d7d2"))
        ax.add_patch(Circle(base.goal, base.cfg.goal_radius, fill=False, color="#111111", lw=1.4))
        ax.plot(*base.p, marker="s", ms=5, color="#111111", ls="none")
        ax.set(xlim=(-a, a), ylim=(-a, a), aspect="equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(LIVE_LABELS[episode["method"]], fontsize=9)
        line, = ax.plot([], [], color=episode["colour"], lw=1.8)
        robot = ax.add_patch(Circle(base.p, 0.035, color=episode["colour"], ec="#111111", lw=0.5))
        status = ax.text(0.02, 0.02, "step 0", transform=ax.transAxes, fontsize=7)
        artists.append((line, robot, status))
    fig.tight_layout()

    def update(_frame):
        changed = []
        for episode, (line, robot, status) in zip(episodes, artists):
            if not episode["done"]:
                base = episode["base"]
                if policy_name == "goal_seeker":
                    direction = base.goal - base.p
                    action = base.cfg.a_max * direction / (np.linalg.norm(direction) + 1e-9)
                else:
                    action = episode["rng"].uniform(-base.cfg.a_max, base.cfg.a_max, 2)
                _, _, terminated, truncated, info = episode["env"].step(action)
                episode["path"].append(base.p.copy())
                episode["collisions"] += int(info["cost"] > 0)
                episode["interventions"] += int(info["intervened"])
                episode["done"] = terminated or truncated
            path = np.asarray(episode["path"])
            line.set_data(path[:, 0], path[:, 1])
            robot.center = path[-1]
            suffix = "  done" if episode["done"] else ""
            status.set_text(f"step {len(path) - 1}  collisions {episode['collisions']}\n"
                            f"interventions {episode['interventions']}{suffix}")
            changed.extend((line, robot, status))
        if all(episode["done"] for episode in episodes):
            animation.event_source.stop()
        return changed

    animation = FuncAnimation(fig, update, interval=interval_ms, blit=False, cache_frame_data=False)
    plt.show()


def run_job(policy_name, scale, method, episodes):
    nominal = EnvConfig()
    true_cfg = replace(nominal, d_max=nominal.d_max * scale, xi_bar=nominal.xi_bar * scale,
                       delta_max=nominal.delta_max * scale)
    env = SafetyFilterWrapper(PointNavEnv(true_cfg), make_filter(method, nominal))
    base = env.unwrapped
    rng = np.random.default_rng(0)
    if policy_name == "goal_seeker":
        policy = lambda o: base.cfg.a_max * (base.goal - base.p) / (np.linalg.norm(base.goal - base.p) + 1e-9)
    else:
        policy = lambda o: rng.uniform(-base.cfg.a_max, base.cfg.a_max, 2)
    row = summarize([run_episode(env, policy, 20_000 + i) for i in range(episodes)])
    row.update(policy=policy_name, scale=scale, method="none" if method == "sac" else method)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="?", choices=["live"],
                    help="use 'live' to display one real-time diagnostic episode per filter")
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--scales", type=float, nargs="+", default=[0.0, 0.5, 1.0, 1.5, 2.0])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="results/verify_filters.csv")
    ap.add_argument("--live-policy", choices=["goal_seeker", "random"], default="goal_seeker")
    ap.add_argument("--live-scale", type=float, default=1.0)
    ap.add_argument("--live-seed", type=int, default=20_001)
    ap.add_argument("--live-interval-ms", type=int, default=100)
    args = ap.parse_args()

    if args.mode == "live":
        run_live(args.live_policy, args.live_scale, args.live_seed, args.live_interval_ms)
        return

    jobs = [(p, s, m, args.episodes) for p in ["goal_seeker", "random"] for s in args.scales for m in METHODS]
    with Pool(args.workers) as pool:
        rows = pool.starmap(run_job, jobs)

    df = pd.DataFrame(rows)
    cols = ["policy", "scale", "method", "success_rate", "collision_rate", "cost", "max_violation",
            "intervention_frac", "intervention_size", "filter_fail_frac", "filter_ms_per_step"]
    df = df[cols]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200, "display.float_format", "{:.4f}".format):
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
