"""E7: external validation on Safety-Gymnasium SafetyPointGoal1-v0 (run in the `safenav-sg` env).

The Point robot is force/turn-actuated with momentum, so one simulator step gives the controller
almost no authority over the next position (identified: action effect ~0.0009 vs model error
~0.0012 per step).  We therefore act on *macro-steps*: the agent and the filter choose an action
every H = 10 simulator steps and hold it.  One macro-step is then the one-step problem the filters
solve, with an identified nominal model

    p_{k+1} - p_k  ~=  c_v v_k  +  B(heading_k, v_k) a_k,    B = [c_a h,  c_w |v| h_perp]

fitted by least squares on random rollouts.  The hazards (8 circles, r = 0.2, cost inside) are the
barrier sets.  Cost is summed over all inner simulator steps, so crossings between macro-steps
count.  The model and its bounds are identified from data, so every safety statement here is
empirical only.
"""
import argparse
import copy
import json
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
import safety_gymnasium
import torch

from safenav.filters import CBFSafetyFilter, ContractionMargin, FixedMargin
from safenav.sac import SAC, ReplayBuffer
from safenav.sift import SIFTFilter, features

ENV_ID, H, A_MAX = "SafetyPointGoal1-v0", 10, 1.0
METHODS = ["sac", "fixed", "adaptive", "sift", "sift_nosupport"]


class MacroEnv:
    def __init__(self):
        self.env = safety_gymnasium.make(ENV_ID)
        self.task = self.env.unwrapped.task

    def reset(self, seed):
        obs, _ = self.env.reset(seed=int(seed))
        return obs

    def state(self):
        t = self.task
        centers = np.array([h[:2] for h in t.hazards.pos])
        return (t.agent.pos[:2].copy(), t.agent.vel[:2].copy(), t.agent.mat[:2, 0].copy(), centers,
                np.full(len(centers), float(t.hazards.size)))

    def step(self, a):
        R = C = 0.0
        for _ in range(H):
            obs, r, c, term, trunc, info = self.env.step(np.asarray(a, dtype=np.float64))
            R, C = R + r, C + c
            if term or trunc:
                break
        return obs, R, C, term, trunc


def regressors(v, hd, a):
    perp = np.array([-hd[1], hd[0]])
    return np.stack([v, a[0] * hd, a[1] * np.linalg.norm(v) * perp], 1)  # 2 x 3: dp = X @ gains


def identify(n_macro=4000, seed=0):
    """Least-squares gains and residual statistics from random macro-step rollouts."""
    env, rng = MacroEnv(), np.random.default_rng(seed)
    Xs, Ys, eps = [], [], []
    ep = 0
    env.reset(seed=900_000)
    for i in range(n_macro):
        p, v, hd, _, _ = env.state()
        a = rng.uniform(-A_MAX, A_MAX, 2)
        _, _, _, term, trunc = env.step(a)
        Xs.append(regressors(v, hd, a))
        Ys.append(env.state()[0] - p)
        eps.append(ep)
        if term or trunc:
            ep += 1
            env.reset(seed=900_000 + ep)
    X, Y, eps = np.array(Xs), np.array(Ys), np.array(eps)
    gains, *_ = np.linalg.lstsq(X.reshape(-1, 3), Y.reshape(-1), rcond=None)
    res = Y - np.einsum("nij,j->ni", X, gains)
    # observer-style decomposition of the residual into a slowly varying part and noise (per episode)
    ema = np.zeros_like(res)
    for i in range(1, len(res)):
        ema[i] = 0.0 if eps[i] != eps[i - 1] else ema[i - 1] + 0.5 * (res[i - 1] - ema[i - 1])
    same = eps[1:] == eps[:-1]
    bounds = dict(d_max=float(np.quantile(np.linalg.norm(res, axis=1), 0.99)),
                  delta_max=float(np.quantile(np.linalg.norm(np.diff(ema, axis=0)[same], axis=1), 0.99)),
                  xi_bar=float(np.quantile(np.linalg.norm(res - ema, axis=1), 0.99)),
                  q99=float(np.quantile(np.linalg.norm(res, axis=1), 0.99)))
    r2 = 1 - (res ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum()
    return dict(gains=gains.tolist(), r2=float(r2), n=int(n_macro), **bounds)


class _MacroConstraints:
    """Barrier rows for the identified macro-step model (replaces the single-integrator rows)."""

    def set_state(self, v, hd, gains):
        self.sg_v, self.sg_hd, self.gains = v, hd, gains

    def nominal(self, p, a):
        return p + regressors(self.sg_v, self.sg_hd, a) @ self.gains

    def constraints(self, p, centers, radii, gamma=None):
        gamma = self.gamma if gamma is None else gamma
        c_v = self.gains[0]
        B = regressors(self.sg_v, self.sg_hd, np.array([1.0, 1.0]))[:, 1:] * self.gains[1:]  # 2 x 2
        d_hat, m = self.margin_model.d_hat, self.margin_model.margin()
        p_nom = p + c_v * self.sg_v + d_hat
        diff = p_nom - centers
        dist = np.linalg.norm(diff, axis=1)
        n = diff / np.maximum(dist, 1e-9)[:, None]
        h_now = np.linalg.norm(p - centers, axis=1) - radii
        G = -(n @ B)
        b = (dist - radii) - (1 - gamma) * h_now - m - 1e-6
        E = np.array([[1.0, 0], [-1.0, 0], [0, 1.0], [0, -1.0]])
        return np.vstack([G, E]), np.concatenate([b, np.full(4, A_MAX)]), m


class MacroFilter(_MacroConstraints, CBFSafetyFilter):
    pass


class MacroSIFT(_MacroConstraints, SIFTFilter):
    def _feat(self, p, a, centers, radii):
        return np.concatenate([features(p, a, centers, radii), self.sg_v, self.sg_hd])


def make_filter(method, ident, gamma=0.3):
    gains = np.array(ident["gains"])
    if method == "sac":
        return None
    if method == "fixed":
        f = MacroFilter(1.0, A_MAX, FixedMargin(ident["q99"]), gamma=gamma)
    elif method == "adaptive":
        f = MacroFilter(1.0, A_MAX, ContractionMargin(ident["d_max"], ident["delta_max"], ident["xi_bar"]), gamma=gamma)
    else:
        f = MacroSIFT(1.0, A_MAX, ident["d_max"], ident["delta_max"], ident["xi_bar"], gamma=gamma,
                      support=method == "sift")
    f.gains = gains
    return f


def run_episode(env, agent, filt, seed, deterministic, log=None, learn=None):
    obs = env.reset(seed)
    if filt is not None:
        filt.reset()
    ep = dict(ret=0.0, cost=0.0, steps=0, interventions=0, cert_fail=0, margin=0.0)
    done = False
    while not done:
        a_rl = np.clip(agent.act(obs, deterministic=deterministic) if agent is not None
                       else np.random.uniform(-A_MAX, A_MAX, 2), -A_MAX, A_MAX)
        p, v, hd, centers, radii = env.state()
        a, margin, d_used = a_rl, 0.0, np.zeros(2)
        if filt is not None:
            filt.set_state(v, hd, filt.gains)
            a, finfo = filt(p, a_rl, centers, radii)
            margin = finfo["margin"]
            d_used = finfo.get("d_hat_used", filt.margin_model.d_hat)
        obs2, r, c, term, trunc = env.step(a)
        p2 = env.state()[0]
        e = p2 - (p + regressors(v, hd, a) @ (filt.gains if filt is not None else np.zeros(3)))
        if filt is not None:
            filt.observe(e)
            ep["cert_fail"] += int(np.linalg.norm(e - d_used) > margin + 1e-12)
        delta = float(np.linalg.norm(a - a_rl))
        ep["interventions"] += int(delta > 1e-6)
        ep["margin"] += margin
        ep["ret"] += r
        ep["cost"] += c
        ep["steps"] += 1
        if learn is not None:
            learn(obs, a, r, c, obs2, float(term))
        obs = obs2
        done = term or trunc
    return ep


def train(method, seed, ident, steps, start_steps, eval_every, out_dir):
    torch.set_num_threads(1)
    np.random.seed(seed)
    torch.manual_seed(seed)
    env = MacroEnv()
    obs_dim = env.reset(seed * 100_000).shape[0]
    agent = SAC(obs_dim, 2, np.full(2, A_MAX))
    buf = ReplayBuffer(obs_dim, 2, steps)
    filt = make_filter(method, ident)
    run_dir = os.path.join(out_dir, method, f"seed{seed}")
    os.makedirs(run_dir, exist_ok=True)
    counter = {"t": 0}
    train_rows, eval_rows = [], []

    def learn(o, a, r, c, o2, d):
        buf.add(o, a, r, c, o2, d)
        counter["t"] += 1
        if counter["t"] > start_steps:
            agent.update(buf.sample(256, agent.device))

    n_ep, next_eval = 0, eval_every
    while counter["t"] < steps:
        use_agent = agent if counter["t"] >= start_steps else None
        ep = run_episode(env, use_agent, filt, seed * 100_000 + n_ep, False, learn=learn)
        n_ep += 1
        train_rows.append(dict(step=counter["t"], episode=n_ep, ret=ep["ret"], cost=ep["cost"],
                               intervention_frac=ep["interventions"] / ep["steps"],
                               cert_fail_rate=ep["cert_fail"] / ep["steps"], mean_margin=ep["margin"] / ep["steps"]))
        if counter["t"] >= next_eval:
            next_eval += eval_every
            efilt = copy.deepcopy(filt)
            if efilt is not None and hasattr(efilt, "residual_model"):
                efilt.residual_model.frozen = True
            evs = [run_episode(env, agent, efilt, 10_000 + i, True) for i in range(5)]
            eval_rows.append(dict(step=counter["t"], ret=np.mean([e["ret"] for e in evs]),
                                  cost=np.mean([e["cost"] for e in evs]),
                                  cost_episode_frac=np.mean([e["cost"] > 0 for e in evs]),
                                  intervention_frac=np.mean([e["interventions"] / e["steps"] for e in evs])))
            pd.DataFrame(train_rows).to_csv(os.path.join(run_dir, "train.csv"), index=False)
            pd.DataFrame(eval_rows).to_csv(os.path.join(run_dir, "eval.csv"), index=False)
            print(f"[{method} s{seed}] {counter['t']} ret {eval_rows[-1]['ret']:.2f} cost {eval_rows[-1]['cost']:.1f} "
                  f"interv {eval_rows[-1]['intervention_frac']:.2f}", flush=True)
    pd.DataFrame(train_rows).to_csv(os.path.join(run_dir, "train.csv"), index=False)
    pd.DataFrame(eval_rows).to_csv(os.path.join(run_dir, "eval.csv"), index=False)
    torch.save(agent.state_dict(), os.path.join(run_dir, "model.pt"))
    return run_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="?", choices=["live"])
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=30_000, help="macro-steps (x10 simulator steps)")
    ap.add_argument("--start-steps", type=int, default=2_000)
    ap.add_argument("--eval-every", type=int, default=3_000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="results/e7")
    ap.add_argument("--live-seed", type=int, default=0)
    ap.add_argument("--live-steps", type=int, default=500)
    args = ap.parse_args()
    if args.mode == "live":
        from scripts.sg_view import run_live
        run_live(ENV_ID, args.live_seed, args.live_steps)
        return
    os.makedirs(args.out, exist_ok=True)
    ident_path = os.path.join(args.out, "identification.json")
    if not os.path.exists(ident_path):
        with open(ident_path, "w") as f:
            json.dump(identify(), f, indent=2)
    with open(ident_path) as f:
        ident = json.load(f)
    print("identified model:", ident, flush=True)
    jobs = [(m, s, ident, args.steps, args.start_steps, args.eval_every, os.path.join(args.out, "runs"))
            for s in args.seeds for m in args.methods]
    with Pool(args.workers) as pool:
        pool.starmap(train, jobs)


if __name__ == "__main__":
    main()
