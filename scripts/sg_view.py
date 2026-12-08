"""Live MuJoCo viewer for one Safety-Gymnasium rollout.

This is a visual sanity check only. It deliberately does not write experimental results and is
kept separate from headless benchmark commands so rendering cannot change a batch's timing.
"""
import argparse
import time

import numpy as np
import safety_gymnasium

TASKS = ["SafetyPointGoal1-v0", "SafetyPointGoal2-v0", "SafetyCarGoal1-v0", "SafetyRacecarGoal2-v0"]


def run_live(task_id="SafetyPointGoal1-v0", seed=0, steps=500, fps=30):
    """Open MuJoCo's native 3-D viewer and execute a random-policy rollout."""
    env = safety_gymnasium.make(task_id, render_mode="human")
    rng = np.random.default_rng(seed)
    try:
        env.reset(seed=seed)
        print(f"3-D viewer: {task_id}; random actions; seed {seed}. Close the viewer to stop.", flush=True)
        frame_time = 1.0 / max(1, fps)
        for step in range(steps):
            started = time.perf_counter()
            action = rng.uniform(env.action_space.low, env.action_space.high).astype(np.float64)
            _, reward, cost, terminated, truncated, _ = env.step(action)
            env.render()
            if step % 50 == 0:
                print(f"step {step:4d}  reward {reward:7.3f}  cost {cost:6.3f}", flush=True)
            if terminated or truncated:
                env.reset(seed=seed + step + 1)
            time.sleep(max(0.0, frame_time - (time.perf_counter() - started)))
    finally:
        env.close()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Open the native MuJoCo 3-D Safety-Gymnasium viewer")
    ap.add_argument("--task", choices=TASKS, default=TASKS[0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--fps", type=int, default=30)
    args = ap.parse_args(argv)
    run_live(args.task, args.seed, args.steps, args.fps)


if __name__ == "__main__":
    main()
