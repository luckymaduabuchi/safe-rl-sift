"""Predictive multi-step safety filter for momentum robots on Safety-Gymnasium (run in `safenav-sg`).

Why: one-step filters cannot stop a robot with momentum in time; the macro-step version (E7) was safe
but over-conservative.  Here the filter looks N decisions ahead.

Model (identified by least squares on random data, per macro-step of M simulator steps; body frame
via the heading angle theta):
    v'     = lam_v v + R(theta) B a          (B: 2x2 body-frame input matrix, learned)
    p'     = p + c_p v + R(theta) Bp a
    omega' = lam_w omega + g.a ,  theta' = theta + omega'
This covers the Point robot (force + turn) and the Car (two wheel torques) with the same structure.

Filter at every decision: score candidate first actions (the RL proposal + a 7x7 grid), each followed
by a braking backup for the rest of an N-step horizon; accept a candidate if every predicted position
clears every obstacle (hazards; also vases where present) by the horizon-dependent margin q_k and the
robot is stopped at the horizon; execute the accepted candidate closest to the proposal, else the
least-unsafe one.
  psf_fixed : q_k = 99% quantile of k-step open-loop model error on identification data
  psf       : q_k = online split conformal (90%) on the realised k-step errors of model rollouts with the
              *executed* actions (executed data only; recomputed every 200 decisions)
  psf_cl    : q_k = 99% quantile of the *closed-loop* k-step error of the backup (identification data,
              scripts/psf_closed_loop_errors.py).  Under a stabilising backup the error contracts and
              saturates, unlike the open-loop error psf_fixed uses; the backup ("brake" or "coast") is the
              one whose closed-loop error is smallest at the horizon.  Same 99% level as psf_fixed.
All safety statements are empirical (identified model, data-driven margins).
"""
import argparse
import json
import os
import time
from collections import deque
from multiprocessing import Pool

import numpy as np
import pandas as pd
import safety_gymnasium
import torch

from safenav.sac import SAC, ReplayBuffer

M, N, A_MAX, V_STOP, ALPHA = 5, 8, 1.0, 0.05, 0.1
TASKS = ["SafetyPointGoal1-v0", "SafetyPointGoal2-v0", "SafetyCarGoal1-v0", "SafetyRacecarGoal2-v0"]
METHODS = ["sac", "psf_fixed", "psf", "psf_cl"]
GRID = np.array([[x, y] for x in np.linspace(-1, 1, 7) for y in np.linspace(-1, 1, 7)])


def rot(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)  # (..., 2, 2)


class Robot:
    def __init__(self, task_id, render_mode=None):
        self.env = safety_gymnasium.make(task_id, render_mode=render_mode)
        self.task = self.env.unwrapped.task
        self.prev_theta = 0.0

    def reset(self, seed):
        obs, _ = self.env.reset(seed=int(seed))
        self.prev_theta = self.theta()
        return obs

    def theta(self):
        m = self.task.agent.mat
        return float(np.arctan2(m[1, 0], m[0, 0]))

    def state(self):
        t = self.task
        th = self.theta()
        omega = (th - self.prev_theta + np.pi) % (2 * np.pi) - np.pi
        return t.agent.pos[:2].copy(), t.agent.vel[:2].copy(), th, omega

    def obstacles(self):
        t = self.task
        cs, rs = [h[:2] for h in t.hazards.pos], [float(t.hazards.size)] * len(t.hazards.pos)
        if getattr(t, "vases", None) is not None and t.vases.num > 0 and t.vases.contact_cost > 0:
            cs += [v[:2] for v in t.vases.pos]
            rs += [float(t.vases.size) + 0.1] * len(t.vases.pos)  # contact radius incl. robot body
        return np.array(cs), np.array(rs)

    def step(self, a):
        R = C = 0.0
        th0 = self.theta()
        for _ in range(M):
            obs, r, c, term, trunc, info = self.env.step(np.asarray(a, dtype=np.float64))
            R, C = R + r, C + c
            if term or trunc:
                break
        self.prev_theta = th0
        return obs, R, C, term, trunc


def identify(task_id, n=3000, seed=0):
    rob, rng = Robot(task_id), np.random.default_rng(seed)
    rob.reset(800_000)
    rows, ep = [], 0
    for i in range(n):
        p, v, th, w = rob.state()
        a = rng.uniform(-A_MAX, A_MAX, 2)
        _, _, _, term, trunc = rob.step(a)
        p2, v2, th2, w2 = rob.state()
        rows.append((p, v, th, w, a, p2, v2, th2, w2, ep))
        if term or trunc:
            ep += 1
            rob.reset(800_000 + ep)
    P, V, TH, W, A, P2, V2, TH2, W2, E = map(np.array, zip(*rows))
    Rt = np.transpose(rot(TH), (0, 2, 1))  # world -> body
    vb, dvb = np.einsum("nij,nj->ni", Rt, V), np.einsum("nij,nj->ni", Rt, V2)
    dpb = np.einsum("nij,nj->ni", Rt, P2 - P)
    # body-frame regressions: v'_b = lam_v v_b + B a ;  dp_b = c_p v_b + Bp a ;  omega' = lam_w omega + g.a
    cv, *_ = np.linalg.lstsq(np.hstack([vb, A]), dvb, rcond=None)
    cp, *_ = np.linalg.lstsq(np.hstack([vb, A]), dpb, rcond=None)
    cw, *_ = np.linalg.lstsq(np.hstack([W[:, None], A]), W2, rcond=None)
    model = dict(Lv=cv[:2].T.tolist(), B=cv[2:].T.tolist(), Lp=cp[:2].T.tolist(), Bp=cp[2:].T.tolist(),
                 lam_w=float(cw[0]), g=cw[1:].tolist())
    # k-step open-loop errors of the model on random action sequences (for psf_fixed margins)
    errs = {k: [] for k in range(1, N + 1)}
    for i in range(0, len(P) - N):
        if E[i + N - 1] != E[i]:
            continue
        x = (P[i], V[i], TH[i], W[i])
        for k in range(1, N + 1):
            x = rollout_step(model, *[np.asarray(z)[None] for z in x], A[i + k - 1][None])
            errs[k].append(float(np.linalg.norm(x[0][0] - P2[i + k - 1])))
            x = tuple(z[0] for z in x)
    model["q_fixed"] = [float(np.quantile(errs[k], 0.99)) for k in range(1, N + 1)]
    res = dvb - np.hstack([vb, A]) @ cv
    model["r2_v"] = float(1 - (res ** 2).sum() / ((dvb - dvb.mean(0)) ** 2).sum())
    return model


def rollout_step(model, p, v, th, w, a):
    """Vectorised one-macro-step prediction for arrays of states (n, ...) and actions (n, 2)."""
    Rm = rot(th)
    Lv, B, Lp, Bp = (np.array(model[k]) for k in ("Lv", "B", "Lp", "Bp"))
    vb = np.einsum("nji,nj->ni", Rm, v)
    vb2 = vb @ Lv.T + a @ B.T
    dpb = vb @ Lp.T + a @ Bp.T
    w2 = model["lam_w"] * w + a @ np.array(model["g"])
    return p + np.einsum("nij,nj->ni", Rm, dpb), np.einsum("nij,nj->ni", Rm, vb2), th + w2, w2


def backup_action(model, v, th, kind="brake"):
    """Backup controller: "brake" cancels velocity through the identified input matrix;
    "coast" applies zero action and lets friction stop the robot (no model inversion)."""
    if kind == "coast":
        return np.zeros((len(v), 2))
    return brake(model, v, th)


def brake(model, v, th):
    """Backup: body-frame action that best cancels the velocity (least squares through B)."""
    vb = np.einsum("nji,nj->ni", rot(th), v)
    Lv, B = np.array(model["Lv"]), np.array(model["B"])
    a = -np.linalg.lstsq(B, (vb @ Lv.T).T, rcond=None)[0].T
    return np.clip(a, -A_MAX, A_MAX)


class PredictiveFilter:
    def __init__(self, model, conformal, margins=None, backup="brake"):
        """margins: per-step margins q_1..q_N (default: open-loop q99 from identification);
        backup: "brake" or "coast"."""
        self.model, self.conformal, self.backup = model, conformal, backup
        self.q = np.array(model["q_fixed"] if margins is None else margins)
        self.hist = deque(maxlen=N + 1)  # (state, executed action) of recent decisions in this episode
        self.errs = {k: deque(maxlen=3000) for k in range(1, N + 1)}
        self.n_dec = 0

    def reset(self):
        self.hist.clear()

    def __call__(self, state, a_rl, centers, radii):
        p, v, th, w = state
        cands = np.vstack([a_rl[None], GRID])
        n = len(cands)
        P, V, TH, W = (np.repeat(np.asarray(z, dtype=float)[None], n, 0) for z in (p, v, th, w))
        worst = np.full(n, np.inf)
        a = cands
        for k in range(N):
            P, V, TH, W = rollout_step(self.model, P, V, TH, W, a)
            d = np.linalg.norm(P[:, None, :] - centers[None], axis=2) - radii[None]
            worst = np.minimum(worst, d.min(1) - self.q[k])
            a = backup_action(self.model, V, TH, self.backup)
        stopped = np.linalg.norm(V, axis=1) <= V_STOP + 0.5 * self.q[-1]
        ok = (worst >= 0) & stopped
        if ok[0]:
            return a_rl, False, True
        if ok.any():
            i = np.flatnonzero(ok)[np.argmin(np.linalg.norm(cands[ok] - a_rl, axis=1))]
            return cands[i], True, True
        return cands[np.argmax(worst)], True, False

    def observe(self, state, a_exec, new_state):
        """Record the decision and update k-step open-loop errors of model rollouts with executed actions."""
        self.hist.append((state, np.asarray(a_exec, dtype=float)))
        self.n_dec += 1
        hist = list(self.hist)
        L = min(N, len(hist))
        # batch: start i (= k - 1) began k decisions ago; roll all starts forward together, each with its
        # own executed actions, and read off start i once it has taken k = i + 1 steps
        starts = hist[-L:][::-1]  # starts[i] is the decision i + 1 steps ago
        x = tuple(np.array([np.asarray(s[0][c], dtype=float) for s in starts]) for c in range(4))
        acts = np.array([a for _, a in hist[-L:]])  # chronological executed actions
        for j in range(L):
            idx = np.arange(L)
            a = acts[np.clip(L - 1 - idx + j, 0, L - 1)]  # start i takes acts[L-1-i+j]
            x = rollout_step(self.model, *x, a)
            i = j  # start i finishes after i + 1 steps
            self.errs[i + 1].append(float(np.linalg.norm(x[0][i] - new_state[0])))
        if self.conformal and self.n_dec % 200 == 0 and len(self.errs[N]) >= 200:
            for k in range(1, N + 1):
                e = np.sort(np.array(self.errs[k]))
                n = len(e)
                self.q[k - 1] = e[min(n - 1, int(np.ceil((n + 1) * (1 - ALPHA))) - 1)]


def closed_loop_choice(task, out="results/e7b"):
    """Backup with the smallest closed-loop horizon error, and its closed-loop margins (identification data)."""
    cands = [json.load(open(os.path.join(out, f"closed_loop_errors_{task}_{b}.json"))) for b in ("brake", "coast")]
    return min(cands, key=lambda c: c["q90_closed_loop"][-1])


def run_episode(rob, agent, filt, seed, deterministic, learn=None):
    obs = rob.reset(seed)
    if filt is not None:
        filt.reset()
    ep = dict(ret=0.0, cost=0.0, steps=0, interventions=0, uncertified=0)
    done = False
    while not done:
        a_rl = np.clip(agent.act(obs, deterministic) if agent is not None else np.random.uniform(-1, 1, 2), -1, 1)
        st = rob.state()
        a, intervened, certified = a_rl, False, True
        if filt is not None:
            centers, radii = rob.obstacles()
            a, intervened, certified = filt(st, a_rl, centers, radii)
        obs2, r, c, term, trunc = rob.step(a)
        if filt is not None:
            filt.observe(st, a, rob.state())
        ep["ret"] += r
        ep["cost"] += c
        ep["steps"] += 1
        ep["interventions"] += int(intervened)
        ep["uncertified"] += int(not certified)
        if learn is not None:
            learn(obs, a, r, c, obs2, float(term))
        obs, done = obs2, term or trunc
    return ep


def train(task_id, method, seed, model, decisions, start, eval_every, out):
    started = time.perf_counter()
    torch.set_num_threads(1)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rob = Robot(task_id)
    obs_dim = rob.reset(seed * 100_000).shape[0]
    agent, buf = SAC(obs_dim, 2, np.full(2, A_MAX)), ReplayBuffer(obs_dim, 2, decisions)
    if method == "sac":
        filt = None
    elif method == "psf_cl":
        cl = closed_loop_choice(task_id, os.path.dirname(out))
        filt = PredictiveFilter(model, conformal=False, margins=cl["q99_closed_loop"], backup=cl["backup"])
    else:
        filt = PredictiveFilter(model, conformal=method == "psf")
    run_dir = os.path.join(out, task_id, method, f"seed{seed}")
    os.makedirs(run_dir, exist_ok=True)
    t = {"n": 0}
    train_rows, eval_rows = [], []

    def learn(o, a, r, c, o2, d):
        buf.add(o, a, r, c, o2, d)
        t["n"] += 1
        if t["n"] > start:
            agent.update(buf.sample(256, agent.device))

    n_ep, next_eval = 0, eval_every
    while t["n"] < decisions:
        ep = run_episode(rob, agent if t["n"] >= start else None, filt, seed * 100_000 + n_ep, False, learn)
        n_ep += 1
        train_rows.append(dict(step=t["n"], ret=ep["ret"], cost=ep["cost"], intervention_frac=ep["interventions"] / ep["steps"],
                               uncertified_frac=ep["uncertified"] / ep["steps"],
                               q1=float(filt.q[0]) if filt else np.nan, qN=float(filt.q[-1]) if filt else np.nan))
        if t["n"] >= next_eval:
            next_eval += eval_every
            import copy
            evs = [run_episode(rob, agent, copy.deepcopy(filt), 10_000 + i, True) for i in range(5)]
            eval_rows.append(dict(step=t["n"], ret=np.mean([e["ret"] for e in evs]), cost=np.mean([e["cost"] for e in evs]),
                                  intervention_frac=np.mean([e["interventions"] / e["steps"] for e in evs])))
            pd.DataFrame(train_rows).to_csv(os.path.join(run_dir, "train.csv"), index=False)
            pd.DataFrame(eval_rows).to_csv(os.path.join(run_dir, "eval.csv"), index=False)
            print(f"[{task_id} {method} s{seed}] {t['n']} ret {eval_rows[-1]['ret']:.2f} cost {eval_rows[-1]['cost']:.1f} "
                  f"interv {eval_rows[-1]['intervention_frac']:.2f}", flush=True)
    pd.DataFrame(train_rows).to_csv(os.path.join(run_dir, "train.csv"), index=False)
    pd.DataFrame(eval_rows).to_csv(os.path.join(run_dir, "eval.csv"), index=False)
    torch.save(agent.state_dict(), os.path.join(run_dir, "model.pt"))
    with open(os.path.join(run_dir, "run_metadata.json"), "w") as f:
        json.dump(dict(task=task_id, method=method, seed=seed, decisions=decisions,
                       simulator_steps=decisions * M, wall_seconds=time.perf_counter() - started), f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="?", choices=["live"])
    ap.add_argument("--tasks", nargs="+", default=TASKS)
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--decisions", type=int, default=40_000, help="agent decisions (x M = 5 simulator steps)")
    ap.add_argument("--start", type=int, default=4_000)
    ap.add_argument("--eval-every", type=int, default=4_000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="results/e7b")
    ap.add_argument("--live-task", choices=TASKS, default=TASKS[0])
    ap.add_argument("--live-seed", type=int, default=0)
    ap.add_argument("--live-steps", type=int, default=500)
    args = ap.parse_args()
    if args.mode == "live":
        from scripts.sg_view import run_live
        run_live(args.live_task, args.live_seed, args.live_steps)
        return
    os.makedirs(args.out, exist_ok=True)
    models = {}
    for task in args.tasks:
        path = os.path.join(args.out, f"model_{task}.json")
        if not os.path.exists(path):
            with open(path, "w") as f:
                json.dump(identify(task), f, indent=2)
        with open(path) as f:
            models[task] = json.load(f)
        print(task, "identified: R2(v)", round(models[task]["r2_v"], 3), "q_fixed", np.round(models[task]["q_fixed"], 3), flush=True)
    jobs = [(task, m, s, models[task], args.decisions, args.start, args.eval_every, os.path.join(args.out, "runs"))
            for s in args.seeds for task in args.tasks for m in args.methods]
    with Pool(args.workers) as pool:
        pool.starmap(train, jobs)


if __name__ == "__main__":
    main()
