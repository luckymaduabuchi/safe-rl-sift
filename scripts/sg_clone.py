"""Exact counterfactual stepping for Safety-Gymnasium (deepcopy is unsupported).

Snapshots the MuJoCo physics state *and* the task RNG (the number of physics substeps per step is
binomially random), runs a counterfactual action through the env's own `simulation_forward`, reads the
result, then restores everything.  Episode bookkeeping (reward, cost, step counters) is never touched.
"""
import numpy as np

FIELDS = ("qpos", "qvel", "act", "qacc_warmstart", "ctrl", "mocap_pos", "mocap_quat")


def snapshot(task):
    d = task.data
    return ({f: getattr(d, f).copy() for f in FIELDS}, float(d.time),
            task.random_generator.random_generator.get_state())


def restore(task, snap):
    import mujoco
    fields, t, rng = snap
    d = task.data
    for f, v in fields.items():
        getattr(d, f)[:] = v
    d.time = t
    task.random_generator.random_generator.set_state(rng)
    mujoco.mj_forward(task.model, d)


def counterfactual_position(task, action, n_steps):
    """Agent xy position after holding `action` for n_steps env steps, without changing the episode."""
    snap = snapshot(task)
    for _ in range(n_steps):
        task.simulation_forward(np.asarray(action, dtype=np.float64))
    pos = task.agent.pos[:2].copy()
    restore(task, snap)
    return pos
