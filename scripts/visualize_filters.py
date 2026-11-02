"""Visualise what scripts/verify_filters.py tests.

Runs one scripted episode through each filter on the same layout and disturbance seed, and writes:
  trajectories.png    one panel per filter: path, interventions, collisions
  filters.gif         the same episodes animated, proposed vs executed action
  verify_summary.png  charts of results/verify_filters.csv, if it exists

    python -m scripts.visualize_filters
    python -m scripts.visualize_filters --policy random --scale 1.5 --methods none fixed adaptive
"""
import argparse
import os
from dataclasses import replace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle, Rectangle

from safenav.env import EnvConfig, PointNavEnv
from safenav.filters import make_filter
from safenav.wrappers import SafetyFilterWrapper

SURFACE, INK, MUTED, GRID, OBSTACLE = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#d6d5cf"
# fixed categorical order: a method keeps its colour whichever subset is plotted
COLORS = {"none": "#2a78d6", "nominal": "#eb6834", "fixed": "#1baf7a", "adaptive": "#eda100"}
MARKERS = {"none": "o", "nominal": "s", "fixed": "^", "adaptive": "D"}  # identity is never colour alone
LABELS = {"none": "No filter", "nominal": "Zero margin (standard CBF)", "fixed": "Fixed margin", "adaptive": "Contraction"}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "text.color": INK, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE})


def run_episode(method, cfg, assumed, policy_name, seed):
    filt = None if method == "none" else make_filter(method, assumed)
    env = SafetyFilterWrapper(PointNavEnv(cfg), filt)
    base = env.unwrapped
    env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    ep = dict(method=method, centers=base.centers.copy(), radii=base.radii.copy(), goal=base.goal.copy(),
              path=[base.p.copy()], proposed=[], executed=[], intervened=[], cost=[], success=False)
    for _ in range(cfg.max_steps):
        if policy_name == "goal_seeker":
            v = base.goal - base.p
            a = cfg.a_max * v / (np.linalg.norm(v) + 1e-9)
        else:
            a = rng.uniform(-cfg.a_max, cfg.a_max, 2)
        _, _, term, trunc, info = env.step(a)
        ep["path"].append(base.p.copy())
        ep["proposed"].append(info["proposed_action"].copy())
        ep["executed"].append(np.asarray(info["executed_action"], dtype=float))
        ep["intervened"].append(info["intervened"])
        ep["cost"].append(info["cost"] > 0)
        if term or trunc:
            ep["success"] = bool(info["success"])
            break
    for k in ("path", "proposed", "executed", "intervened", "cost"):
        ep[k] = np.asarray(ep[k])
    return ep


def find_seed(cfg, assumed, policy_name, start=20_000, tries=200):
    """First evaluation seed where the unfiltered robot collides, so the filters have something to do."""
    for seed in range(start, start + tries):
        if run_episode("none", cfg, assumed, policy_name, seed)["cost"].sum() >= 3:
            return seed
    return start


def outcome(ep):
    goal = "reached goal" if ep["success"] else "no goal"
    return f"{goal}, {int(ep['cost'].sum())} collision steps, {int(ep['intervened'].sum())} interventions"


def draw_world(ax, ep, cfg):
    a = cfg.arena
    arena = ax.add_patch(Rectangle((-a, -a), 2 * a, 2 * a, fill=False, edgecolor=MUTED, lw=1, zorder=3))
    for c, r in zip(ep["centers"], ep["radii"]):
        # inflated by the robot radius: the robot's centre is inside a circle exactly when it collides
        ax.add_patch(Circle(c, r + cfg.robot_radius, facecolor=OBSTACLE, edgecolor="none", clip_path=arena))
    ax.add_patch(Circle(ep["goal"], cfg.goal_radius, fill=False, edgecolor=INK, lw=1.5))
    ax.annotate("goal", ep["goal"], xytext=(0, cfg.goal_radius * 90), textcoords="offset points", ha="center",
                color=MUTED, fontsize=8)
    ax.plot(*ep["path"][0], marker="s", ms=6, color=INK, ls="none")
    ax.set_xlim(-a - 0.03, a + 0.03)
    ax.set_ylim(-a - 0.03, a + 0.03)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)


def panel_title(ax, ep, y=1.02):
    ax.set_title(LABELS[ep["method"]], loc="left", fontsize=11, fontweight="bold", y=y + 0.05)
    ax.text(0, y, outcome(ep), transform=ax.transAxes, fontsize=8, color=MUTED)


def plot_trajectories(eps, cfg, title, path):
    n = len(eps)
    fig, axes = plt.subplots(1, n, figsize=(3.5 * n, 4.5), squeeze=False)
    for ax, ep in zip(axes[0], eps):
        draw_world(ax, ep, cfg)
        ax.plot(*ep["path"].T, color=COLORS[ep["method"]], lw=2, solid_capstyle="round")
        p = ep["path"][1:]
        if ep["intervened"].any():
            ax.plot(*p[ep["intervened"]].T, ls="none", marker="o", ms=5, mfc="none", mec=MUTED, mew=0.8)
        if ep["cost"].any():
            ax.plot(*p[ep["cost"]].T, ls="none", marker="x", ms=7, color=INK, mew=1.8)
        panel_title(ax, ep)
    keys = [plt.Line2D([], [], marker="s", ls="none", color=INK, ms=6, label="start"),
            plt.Line2D([], [], marker="o", ls="none", mfc="none", mec=MUTED, ms=5, label="filter changed the action"),
            plt.Line2D([], [], marker="x", ls="none", color=INK, ms=7, mew=1.8, label="inside an obstacle (collision)"),
            plt.Rectangle((0, 0), 1, 1, fc=OBSTACLE, ec="none", label="obstacle, widened by the robot's radius")]
    fig.legend(handles=keys, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def animate(eps, cfg, title, path, fps=6, arrow=0.22):
    n = len(eps)
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 4.1), squeeze=False)
    artists = []
    for ax, ep in zip(axes[0], eps):
        draw_world(ax, ep, cfg)
        color = COLORS[ep["method"]]
        trail, = ax.plot([], [], color=color, lw=2)
        robot = Circle(ep["path"][0], 0.035, facecolor=color, edgecolor=INK, lw=0.8, zorder=5)
        ax.add_patch(robot)
        prop = ax.quiver([0], [0], [0], [0], angles="xy", scale_units="xy", scale=1, color=MUTED, width=0.012, zorder=6)
        exe = ax.quiver([0], [0], [0], [0], angles="xy", scale_units="xy", scale=1, color=INK, width=0.012, zorder=7)
        ax.set_title(LABELS[ep["method"]], loc="left", fontsize=10, fontweight="bold", y=1.06)
        status = ax.text(0, 1.015, "", transform=ax.transAxes, fontsize=8, color=MUTED)
        artists.append((ep, trail, robot, prop, exe, status))
    keys = [plt.Line2D([], [], color=MUTED, lw=2, label="action the policy proposed"),
            plt.Line2D([], [], color=INK, lw=2, label="action actually executed")]
    fig.legend(handles=keys, loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    length = max(len(e["executed"]) for e in eps)
    frames = list(range(length)) + [length - 1] * (2 * fps)  # every step, then hold on the last frame

    def update(f):
        out = []
        for ep, trail, robot, prop, exe, status in artists:
            i = min(f, len(ep["executed"]) - 1)
            p = ep["path"][i]
            trail.set_data(*ep["path"][: i + 1].T)
            robot.center = p
            prop.set_offsets([p])
            prop.set_UVC(*(ep["proposed"][i] * arrow))
            exe.set_offsets([p])
            exe.set_UVC(*(ep["executed"][i] * arrow))
            status.set_text(f"step {i}   collision steps {int(ep['cost'][: i + 1].sum())}   "
                            f"interventions {int(ep['intervened'][: i + 1].sum())}")
            out += [trail, robot, prop, exe, status]
        return out

    FuncAnimation(fig, update, frames=frames, blit=False).save(path, writer=PillowWriter(fps=fps), dpi=75)
    plt.close(fig)


def plot_summary(csv_path, path):
    """Small multiples: one row per scripted policy, one column per metric, one shared scale."""
    df = pd.read_csv(csv_path)
    df = df[df.method.isin(COLORS)]
    metrics = [("collision_rate", "Episodes with a collision"), ("success_rate", "Episodes reaching the goal"),
               ("intervention_frac", "Steps where the filter acted")]
    policies = [("goal_seeker", "Goal seeker (ignores obstacles)"), ("random", "Random actions")]
    fig, axes = plt.subplots(len(policies), len(metrics), figsize=(11, 6), sharex=True, sharey=True)
    for r, (policy, plabel) in enumerate(policies):
        for c, (col, mlabel) in enumerate(metrics):
            ax = axes[r, c]
            d = df[df.policy == policy]
            ax.axvline(1.0, color=MUTED, lw=1, ls=(0, (3, 3)))
            for m in COLORS:
                g = d[d.method == m].sort_values("scale")
                ax.plot(g["scale"], g[col], color=COLORS[m], lw=2, marker=MARKERS[m], ms=6, mec=SURFACE, mew=1.2, label=LABELS[m])
            ax.set_ylim(-0.03, 1.03)
            ax.set_yticks([0, 0.5, 1])
            ax.set_yticklabels(["0%", "50%", "100%"])
            ax.grid(axis="y", color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.tick_params(length=0)
            if r == 0:
                ax.set_title(mlabel, loc="left", fontsize=11, fontweight="bold")
            if c == 0:
                ax.set_ylabel(plabel)
    axes[0, 0].annotate("assumed bound", (1.0, 1.0), xytext=(4, -2), textcoords="offset points", fontsize=8, color=MUTED, va="top")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.supxlabel("True disturbance, as a multiple of the assumed bound", fontsize=10, color=MUTED, y=0.075)
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="goal_seeker", choices=["goal_seeker", "random"])
    ap.add_argument("--scale", type=float, default=1.0, help="true disturbance as a multiple of the assumed bound")
    ap.add_argument("--methods", nargs="+", default=list(COLORS), choices=list(COLORS))
    ap.add_argument("--seed", type=int, default=None, help="episode seed (default: first one where 'none' collides)")
    ap.add_argument("--out", default="results/visualize")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    assumed = EnvConfig()
    cfg = replace(assumed, d_max=assumed.d_max * args.scale, xi_bar=assumed.xi_bar * args.scale,
                  delta_max=assumed.delta_max * args.scale)
    seed = find_seed(cfg, assumed, args.policy) if args.seed is None else args.seed
    eps = [run_episode(m, cfg, assumed, args.policy, seed) for m in args.methods]
    title = f"Same episode through each filter: {args.policy.replace('_', ' ')}, disturbance {args.scale:g}× assumed bound, seed {seed}"
    plot_trajectories(eps, cfg, title, os.path.join(args.out, "trajectories.png"))
    animate(eps, cfg, title, os.path.join(args.out, "filters.gif"))
    wrote = ["trajectories.png", "filters.gif"]
    if os.path.exists("results/verify_filters.csv"):
        plot_summary("results/verify_filters.csv", os.path.join(args.out, "verify_summary.png"))
        wrote.append("verify_summary.png")
    for ep in eps:
        print(f"{LABELS[ep['method']]:>28}: {outcome(ep)}")
    print("wrote", ", ".join(os.path.join(args.out, w) for w in wrote))


if __name__ == "__main__":
    main()
