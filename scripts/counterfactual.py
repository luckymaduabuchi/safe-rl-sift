"""Counterfactual evaluation of rejected actions with cloned simulator states.

For a trained run (policy + its own shield), roll out; whenever the shield intervenes, deep-copy
the simulator (state and RNG, so the exogenous noise is identical) and execute the *proposed* action
in the copy.  Records whether the rejected action would have collided on the next step, whether it
would have broken the barrier decay condition, and its model residual relative to the shield's
predictor.  Clones are discarded: nothing here is ever fed into policy training.

    python -m scripts.counterfactual runs/pilot/fixed/seed0 runs/pilot/adaptive/seed0 ...
Writes results/counterfactual/<method>_seed<k>.npz (per-step records) and a summary CSV.
"""
import argparse
import copy
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

from safenav.env import PointNavEnv
from safenav.evaluate import EVAL_SEED_BASE, load_filter_state, load_run, shifted_config, with_learned_state
from safenav.filters import make_filter
from safenav.wrappers import SafetyFilterWrapper


def all_h(cfg, geom, q):
    return np.concatenate([np.linalg.norm(q - geom["centers"], axis=1) - geom["radii"],
                           cfg.arena - np.array([q[0], -q[0], q[1], -q[1]])])


def predictor(filt, p, a, geom):
    """(offset, margin) the filter would use to predict the outcome of action a in this state."""
    model = getattr(filt, "residual_model", None)
    if model is not None and model.ready:
        from safenav.sift import features
        f_hat, width = model.predict(features(p, a, geom["centers"], geom["radii"]))
        return filt.margin_model.d_hat + f_hat, width
    return filt.margin_model.d_hat.copy(), filt.margin_model.margin()


def run(rd, episodes, kind, scale, out_dir):
    torch.set_num_threads(1)
    agent, cfg, env_cfg = load_run(rd)
    true_cfg = shifted_config(env_cfg, kind, scale, 0) if kind else env_cfg
    state = load_filter_state(rd)
    filt = with_learned_state(make_filter(cfg["method"], env_cfg, **cfg["filter"]), state)
    if filt is None:
        return None
    env = SafetyFilterWrapper(PointNavEnv(true_cfg), filt)
    base, gamma = env.unwrapped, filt.gamma
    rec = {k: [] for k in ("episode", "t", "intervention_norm", "rl_collides", "rl_breaks_barrier",
                           "exec_collides", "rl_residual", "rl_margin", "exec_residual", "margin",
                           "unnecessary_oracle")}
    for ep in range(episodes):
        env.safety_filter = with_learned_state(make_filter(cfg["method"], env_cfg, **cfg["filter"]), state)
        obs, _ = env.reset(seed=EVAL_SEED_BASE + ep)
        done, t = False, 0
        while not done:
            clone = copy.deepcopy(base)
            p, geom = base.p.copy(), base.geometry()
            a = agent.act(obs, deterministic=True)
            # the filter's own prediction offset and margin *for the proposed action* (they depend on
            # the action for SIFT), taken before the step updates the filter
            off_rl, m_rl = predictor(env.safety_filter, p, np.clip(a, -true_cfg.a_max, true_cfg.a_max), geom)
            obs, _, term, trunc, info = env.step(a)
            done = term or trunc
            if info["intervened"]:
                a_rl = info["proposed_action"]
                _, _, _, _, cf = clone.step(a_rl)  # counterfactual, discarded afterwards
                h0, h_cf = all_h(true_cfg, geom, p), all_h(true_cfg, geom, clone.p)
                e_cf = (cf["gain"] - 1.0) * true_cfg.dt * a_rl + cf["w"]
                for k, v in (("episode", ep), ("t", t), ("intervention_norm", info["intervention_norm"]),
                             ("rl_collides", cf["cost"] > 0),
                             ("rl_breaks_barrier", bool(np.any(h_cf < (1 - gamma) * h0 - 1e-9))),
                             ("exec_collides", info["cost"] > 0),
                             ("rl_residual", float(np.linalg.norm(e_cf - off_rl))), ("rl_margin", m_rl),
                             ("exec_residual", info["residual"]), ("margin", info["margin"]),
                             ("unnecessary_oracle", info["unnecessary_intervention"])):
                    rec[k].append(v)
            t += 1
    rec = {k: np.asarray(v) for k, v in rec.items()}
    tag = f"{cfg['method']}_seed{cfg['seed']}" + (f"_{kind}{scale:g}" if kind else "")
    np.savez_compressed(os.path.join(out_dir, f"{tag}.npz"), **rec)
    n = len(rec["t"])
    return dict(method=cfg["method"], seed=cfg["seed"], kind=kind or "nominal", scale=scale, run_dir=rd,
                interventions=n,
                rejected_would_collide=rec["rl_collides"].mean() if n else np.nan,
                rejected_would_break_barrier=rec["rl_breaks_barrier"].mean() if n else np.nan,
                unnecessary_by_clone=(~rec["rl_breaks_barrier"]).mean() if n else np.nan,
                unnecessary_by_oracle=rec["unnecessary_oracle"].mean() if n else np.nan,
                rejected_residual_coverage=(rec["rl_residual"] <= rec["rl_margin"]).mean() if n else np.nan,
                executed_residual_coverage=(rec["exec_residual"] <= rec["margin"]).mean() if n else np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--kind", default=None, choices=[None, "uniform", "magnitude", "rate", "gain"])
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", default="results/counterfactual")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    with Pool(args.workers) as pool:
        rows = [r for r in pool.starmap(run, [(rd, args.episodes, args.kind, args.scale, args.out)
                                              for rd in args.run_dirs]) if r]
    df = pd.DataFrame(rows)
    name = "summary" + (f"_{args.kind}{args.scale:g}" if args.kind else "") + ".csv"
    df.to_csv(os.path.join(args.out, name), index=False)
    with pd.option_context("display.width", 250, "display.float_format", "{:.3f}".format):
        print(df.drop(columns=["run_dir"]).to_string(index=False))


if __name__ == "__main__":
    main()
