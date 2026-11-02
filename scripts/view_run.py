"""Play one live evaluation episode from a completed custom point-robot training run.

Example:
    python -m scripts.view_run runs/neurips_20261025_corrected_long_horizon_gain/adaptive/seed0
"""
import argparse

from safenav.env import PointNavEnv
from safenav.evaluate import load_filter_state, load_run, with_learned_state
from safenav.filters import make_filter
from safenav.live import show_point_episode
from safenav.wrappers import SafetyFilterWrapper


def main():
    ap = argparse.ArgumentParser(description="Live viewer for a completed point-robot run")
    ap.add_argument("run_dir", help="directory containing config.json and model.pt")
    ap.add_argument("--seed", type=int, default=10_000, help="evaluation-layout seed")
    ap.add_argument("--interval-ms", type=int, default=100)
    args = ap.parse_args()

    agent, cfg, env_cfg = load_run(args.run_dir)
    if cfg["method"] == "sac":
        filt = None
    else:
        fargs = dict(cfg.get("filter", {}))
        assumed_scale = fargs.pop("assumed_scale", 1.0)
        filt = make_filter(cfg["method"], env_cfg, assumed_scale=assumed_scale, **fargs)
        filt = with_learned_state(filt, load_filter_state(args.run_dir))
    env = SafetyFilterWrapper(PointNavEnv(env_cfg), filt)
    show_point_episode(env, lambda obs: agent.act(obs, deterministic=True), args.seed,
                       title=f"{cfg['method']}, trained seed {cfg['seed']}", interval_ms=args.interval_ms)


if __name__ == "__main__":
    main()
