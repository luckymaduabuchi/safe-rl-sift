"""Reference constrained-RL baselines with OmniSafe 0.5.0 (run in the `safenav-omni` env).

1. On *our* navigation CMDP (registered as an OmniSafe custom env): validates whether our SAC-Lagrangian
   failure is an implementation problem (if OmniSafe's SACLag/PPOLag learn) or a property of the task.
2. On Safety-Gymnasium SafetyPointGoal1 (E7's task), for comparison with the filters.
Writes OmniSafe's own logs under results/omnisafe/<algo>-{<env>}/seed-*/progress.csv.
"""
import argparse
import csv
import os
import sys
from dataclasses import replace
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from gymnasium import spaces
from omnisafe.envs.core import CMDP, env_register

from safenav.env import ENV_VARIANTS, EnvConfig, PointNavEnv


@env_register
class SafeNavCMDP(CMDP):
    _support_envs = ["SafeNav-nominal-v0", "SafeNav-gain-v0"]
    need_auto_reset_wrapper = True
    need_time_limit_wrapper = False  # the env truncates itself at max_steps
    _num_envs = 1
    metadata = {}

    def __init__(self, env_id, **kwargs):
        variant = env_id.split("-")[1]
        self._env = PointNavEnv(replace(EnvConfig(), **ENV_VARIANTS[variant]))
        o, a = self._env.observation_space, self._env.action_space
        self._observation_space = spaces.Box(o.low, o.high, o.shape, np.float32)
        self._action_space = spaces.Box(a.low, a.high, a.shape, np.float32)
        self._max_episode_steps = self._env.cfg.max_steps
        self.env_spec_log = {}

    def step(self, action):
        obs, r, term, trunc, info = self._env.step(action.detach().cpu().numpy())
        obs = torch.as_tensor(obs, dtype=torch.float32)
        return (obs, torch.as_tensor(r, dtype=torch.float32), torch.as_tensor(info["cost"], dtype=torch.float32),
                torch.as_tensor(term), torch.as_tensor(trunc), {"final_observation": obs})

    def reset(self, seed=None, options=None):
        obs, info = self._env.reset(seed=seed)
        return torch.as_tensor(obs, dtype=torch.float32), info

    @property
    def max_episode_steps(self):
        return self._max_episode_steps

    def set_seed(self, seed):
        self.reset(seed=seed)

    def render(self):
        return None

    def close(self):
        pass


def run(algo, env_id, seed, steps, cost_limit, out, adjusted=False):
    import omnisafe
    torch.set_num_threads(1)
    spe = 2000 if env_id.startswith("SafeNav") else 10000
    cfg = {"seed": seed,
           "train_cfgs": {"total_steps": steps, "vector_env_nums": 1, "parallel": 1, "device": "cpu", "torch_threads": 1},
           "algo_cfgs": {"steps_per_epoch": spe},
           # one log directory per budget: OmniSafe names run folders by seed + a 1-second timestamp,
           # so concurrent runs of the same algorithm/env/seed would otherwise share (and corrupt) one log
           "logger_cfgs": {"use_wandb": False, "use_tensorboard": False,
                           "log_dir": os.path.join(out, f"{steps // 1000}k")}}
    # CPO enforces its trust-region constraint directly and OmniSafe's CPO schema rejects
    # Lagrangian-specific options. SACLag/PPOLag use the explicit cost limit instead.
    if cost_limit is not None and algo != "CPO":
        cfg["lagrange_cfgs"] = {"cost_limit": cost_limit}
    if adjusted:
        # OmniSafe's SACLag defaults (warmup_epochs = 100, i.e. 200k steps before the multiplier is ever
        # updated, then lambda_lr = 1e-5) never enforce the constraint within our budgets.  One stated
        # adjustment: warm up for 10% of the budget and use lambda_lr = 0.01; nothing else is changed.
        cfg["algo_cfgs"]["warmup_epochs"] = max(1, int(0.1 * steps / spe))
        cfg.setdefault("lagrange_cfgs", {})["lambda_lr"] = 0.01
    omnisafe.Agent(algo, env_id, custom_cfgs=cfg).learn()
    return f"{algo} {env_id} seed {seed} done"


def completed_jobs(out):
    """Return baseline cells with a log that actually reached its requested budget.

    OmniSafe appends a timestamp to run directories.  Interrupted runs must not
    be treated as evidence, nor should they block a fresh, separately logged
    retry.  A cell is therefore complete only when at least one matching
    ``progress.csv`` reports ``TotalEnvSteps >= requested_steps``.
    """
    complete = set()
    if not os.path.isdir(out):
        return complete
    for root, _, files in os.walk(out):
        if "progress.csv" not in files:
            continue
        parts = os.path.relpath(root, out).split(os.sep)
        if len(parts) < 3 or not parts[0].endswith("k"):
            continue
        try:
            requested = int(parts[0][:-1]) * 1000
            algo_env = parts[1]
            algo, env = algo_env.split("-{", 1)
            env = env.rstrip("}")
            seed = int(parts[2].split("-", 2)[1])
        except (ValueError, IndexError):
            continue
        try:
            with open(os.path.join(root, "progress.csv"), newline="") as f:
                rows = list(csv.DictReader(f))
            observed = max(float(row.get("TotalEnvSteps", "nan")) for row in rows)
        except (OSError, ValueError, TypeError):
            continue
        if observed >= requested:
            complete.add((algo, env, seed, requested))
    return complete


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="results/omnisafe")
    ap.add_argument("--algorithms", nargs="+", default=["SACLag", "PPOLag"],
                    choices=["SACLag", "PPOLag", "CPO"],
                    help="conventional CMDP baselines; CPO is opt-in because it is substantially slower")
    ap.add_argument("--safety-envs", nargs="+", default=["SafetyPointGoal1-v0"],
                    help="Safety-Gymnasium tasks for the external comparison")
    ap.add_argument("--adjusted-sac", action="store_true",
                    help="only run SACLag with the budget-adjusted multiplier schedule on our env")
    ap.add_argument("--resume", action="store_true",
                    help="skip cells with an existing progress log that reached its requested step budget")
    args = ap.parse_args()
    if args.adjusted_sac:
        jobs = [("SACLag", env_id, s, steps, 2.0, args.out, True) for s in args.seeds
                for env_id in ("SafeNav-nominal-v0", "SafeNav-gain-v0") for steps in (60_000, 300_000)]
        if args.resume:
            done = completed_jobs(args.out)
            jobs = [j for j in jobs if (j[0], j[1], j[2], j[3]) not in done]
        print(f"Launching {len(jobs)} adjusted-SAC cells", flush=True)
        with Pool(args.workers) as pool:
            for msg in pool.starmap(run, jobs):
                print(msg, flush=True)
        return
    jobs = []
    for s in args.seeds:
        for env_id in ("SafeNav-nominal-v0", "SafeNav-gain-v0"):
            for algo in args.algorithms:
                # Off-policy and on-policy methods receive their usual distinct budgets; report both
                # environment steps and wall-clock compute rather than calling these equal samples.
                steps = 60_000 if algo == "SACLag" else 300_000
                jobs.append((algo, env_id, s, steps, 2.0, args.out))
        for env_id in args.safety_envs:
            for algo in args.algorithms:
                steps = 200_000 if algo == "SACLag" else 500_000
                jobs.append((algo, env_id, s, steps, None, args.out))
    if args.resume:
        done = completed_jobs(args.out)
        jobs = [j for j in jobs if (j[0], j[1], j[2], j[3]) not in done]
    print(f"Launching {len(jobs)} baseline cells", flush=True)
    with Pool(args.workers) as pool:
        for msg in pool.starmap(run, jobs):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
