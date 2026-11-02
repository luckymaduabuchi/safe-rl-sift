"""Small interactive viewer for one actual PointNavEnv episode.

It is intentionally opt-in: importing the training/evaluation modules remains safe on headless
machines and cluster workers.  The viewer advances the supplied environment once per GUI frame.
"""
import numpy as np


def ensure_interactive_backend():
    """Select a GUI backend or fail clearly instead of silently using non-interactive Agg."""
    import matplotlib

    noninteractive = {"agg", "cairo", "pdf", "pgf", "ps", "svg", "template"}
    if matplotlib.get_backend().lower() not in noninteractive:
        return
    errors = []
    for backend in ("TkAgg", "QtAgg"):
        try:
            matplotlib.use(backend, force=True)
            return
        except (ImportError, RuntimeError) as exc:
            errors.append(f"{backend}: {exc}")
    raise RuntimeError(
        "No graphical Matplotlib backend is available. Run this from the desktop, then install Tk "
        "with `conda install -n safenav -c conda-forge tk`, or install a Qt backend. "
        + " | ".join(errors)
    )


def show_point_episode(env, policy, seed, title="Live point-robot episode", interval_ms=100):
    """Open a desktop window and execute ``env.step`` once per animation frame."""
    ensure_interactive_backend()
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.patches import Circle

    obs, _ = env.reset(seed=seed)
    base = env.unwrapped
    fig, ax = plt.subplots(figsize=(6, 6))
    fig.suptitle(title)
    a = base.cfg.arena
    for center, radius in zip(base.centers, base.radii):
        ax.add_patch(Circle(center, radius + base.cfg.robot_radius, color="#d7d7d2"))
    ax.add_patch(Circle(base.goal, base.cfg.goal_radius, fill=False, color="#111111", lw=1.5))
    ax.plot(*base.p, marker="s", ms=7, color="#111111", ls="none", label="start")
    ax.set(xlim=(-a, a), ylim=(-a, a), aspect="equal")
    ax.set_xticks([])
    ax.set_yticks([])
    path = [base.p.copy()]
    line, = ax.plot([], [], color="#1976d2", lw=2, label="robot path")
    robot = ax.add_patch(Circle(base.p, 0.035, color="#1976d2", ec="#111111", lw=0.6))
    status = ax.text(0.02, 0.02, "step 0", transform=ax.transAxes, fontsize=9)
    ax.legend(loc="upper right", frameon=False)
    state = {"obs": obs, "done": False, "cost": 0, "interventions": 0, "step": 0}

    def update(_):
        if not state["done"]:
            action = policy(state["obs"])
            state["obs"], _, term, trunc, info = env.step(action)
            state["done"] = term or trunc
            state["step"] += 1
            state["cost"] += int(info.get("cost", 0) > 0)
            state["interventions"] += int(info.get("intervened", False))
            path.append(base.p.copy())
        data = np.asarray(path)
        line.set_data(data[:, 0], data[:, 1])
        robot.center = data[-1]
        end = " — done" if state["done"] else ""
        status.set_text(f"step {state['step']}  collision steps {state['cost']}  "
                        f"interventions {state['interventions']}{end}")
        if state["done"]:
            animation.event_source.stop()
        return line, robot, status

    animation = FuncAnimation(fig, update, interval=interval_ms, blit=False, cache_frame_data=False)
    plt.show()
