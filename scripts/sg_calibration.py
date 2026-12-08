"""E1-SG: shield-induced miscalibration with *natural* model error (Safety-Gymnasium; run in `safenav-sg`).

The identified linear body-frame model (scripts/sg_predictive.py) cannot represent the robots' nonlinear
turning dynamics, so its one-step error depends on the action without any designed misspecification.

Design, as in E1:
  fixed   the trained, unfiltered SAC policy (stochastic), the task, the data size
  varied  the shield: the closed-loop predictive filter with its margins scaled by lam in {0.5, 1, 2}
For every decision: the executed action's one-step (macro-step) model residual; at interventions, the
rejected action's residual from an exact physics clone (scripts/sg_clone.py; never used for training).
Residual models fitted on executed data only: constant, MLP + global conformal, MLP + support-aware
conformal, fixed-k local conformal, covariate-shift weighted conformal, and a conformalised deep
ensemble. Coverage on executed vs rejected, and L_hat (gap theorem).
Writes results/e1_sg/.
"""
import argparse
import json
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

from safenav.sac import SAC
from scripts.sg_clone import counterfactual_position
from scripts.sg_predictive import M, PredictiveFilter, Robot, closed_loop_choice, rollout_step
from scripts.shield_calibration import (choose_beta, conformal_q, fit_density_ratio, fit_kmm_ratio, fit_mlp,
                                        knn_dist, local_conformal_widths, split_episode_roles,
                                        weighted_conformal_widths)

LAMS = [0.5, 1.0, 2.0]


def features(state, a):
    p, v, th, w = state
    return np.concatenate([a, v, [np.cos(th), np.sin(th), w]])


def collect(task, lam, seed, n, source):
    torch.set_num_threads(1)
    model = json.load(open(os.path.join(source, f"model_{task}.json")))
    cl = closed_loop_choice(task, source)
    filt = PredictiveFilter(model, conformal=False, margins=lam * np.array(cl["q99_closed_loop"]), backup=cl["backup"])
    rob = Robot(task)
    obs = rob.reset(seed * 1000)
    agent = SAC(obs.shape[0], 2, np.ones(2))
    agent.load_state_dict(torch.load(os.path.join(source, "runs", task, "sac", "seed0", "model.pt"),
                                     map_location="cpu", weights_only=True))
    torch.manual_seed(seed)
    rec = {k: [] for k in ("x_exec", "x_rej", "r_exec", "r_rej", "intervened", "episode", "delta")}
    ep = 0
    while len(rec["r_exec"]) < n:
        a_rl = np.clip(agent.act(obs, False), -1, 1)
        st = rob.state()
        centers, radii = rob.obstacles()
        a, intervened, _ = filt(st, a_rl, centers, radii)
        pred = lambda act: rollout_step(model, *[np.asarray(z, dtype=float)[None] for z in st], np.asarray(act)[None])[0][0]
        r_rej = counterfactual_position(rob.task, a_rl, M) - pred(a_rl) if intervened else np.full(2, np.nan)
        obs, _, _, term, trunc = rob.step(a)
        r_exec = rob.state()[0] - pred(a)
        filt.observe(st, a, rob.state())
        for k, v in (("x_exec", features(st, a)), ("x_rej", features(st, a_rl)), ("r_exec", r_exec), ("r_rej", r_rej),
                     ("intervened", intervened), ("episode", ep), ("delta", float(np.linalg.norm(a - a_rl)))):
            rec[k].append(v)
        if term or trunc:
            ep += 1
            obs = rob.reset(seed * 1000 + ep)
            filt.reset()
    return {k: np.asarray(v) for k, v in rec.items()}


def ensemble_fit(z, y, seed, n=5):
    rng = np.random.default_rng(seed)
    members = [fit_mlp(z[b], y[b], seed=seed * 10 + k) for k, b in
               enumerate(rng.choice(len(z), (n, len(z)), replace=True))]

    def predict(q):
        outs = np.stack([m(q) for m in members])
        return outs.mean(0), np.linalg.norm(outs.std(0), axis=-1)
    return predict


def analyse(tr, te, seed):
    rng = np.random.default_rng(seed)
    fit, tune, cal = split_episode_roles(tr["episode"], rng)
    X, R = tr["x_exec"], tr["r_exec"]
    mu, sd = X[fit].mean(0), X[fit].std(0) + 1e-6
    z = lambda a: (a - mu) / sd
    I = te["intervened"]
    sets = {"executed": (te["x_exec"], te["r_exec"]), "rejected": (te["x_rej"][I], te["r_rej"][I])}
    mean = R[fit].mean(0)
    mlp = fit_mlp(z(X[fit]), R[fit], seed=seed)
    s_tune = np.linalg.norm(R[tune] - mlp(z(X[tune])), axis=1)
    d_tune = knn_dist(z(X[fit]), z(X[tune]))
    beta = choose_beta(s_tune, d_tune, np.quantile(d_tune, [0.5, 0.9, 0.99]), rng)
    s_cal = np.linalg.norm(R[cal] - mlp(z(X[cal])), axis=1)
    d_cal = knn_dist(z(X[fit]), z(X[cal]))
    x_prop_fit = tr["x_rej"][fit][tr["intervened"][fit]]
    ratio = fit_density_ratio(z(X[fit]), z(x_prop_fit), seed)
    w_cal = ratio(z(X[cal]))
    kmm_ratio = fit_kmm_ratio(z(X[cal]), z(x_prop_fit), seed)
    w_cal_kmm = kmm_ratio(z(X[cal]))
    ens = ensemble_fit(z(X[fit]), R[fit], seed)
    m_cal, sd_cal = ens(z(X[cal]))
    s0 = float(np.median(sd_cal)) + 1e-9
    q = dict(const=conformal_q(np.linalg.norm(R[cal] - mean, axis=1)), mlp=conformal_q(s_cal),
             support=conformal_q(s_cal / (1 + beta * d_cal)),
             ens=conformal_q(np.linalg.norm(R[cal] - m_cal, axis=1) / (sd_cal + s0)))
    rows = []
    for name, (x, r) in sets.items():
        if len(r) == 0:
            continue
        dd = knn_dist(z(X[fit]), z(x))
        e_c = np.linalg.norm(r - mean, axis=1)
        e_m = np.linalg.norm(r - mlp(z(x)), axis=1)
        m_e, sd_e = ens(z(x))
        e_e = np.linalg.norm(r - m_e, axis=1)
        mlp_bounds = (("mlp_global", e_m, np.full(len(r), q["mlp"])),
                      ("mlp_support", e_m, q["support"] * (1 + beta * dd)),
                      ("mlp_local_knn", e_m, local_conformal_widths(z(X[cal]), s_cal, z(x))),
                      ("mlp_weighted_shift", e_m,
                       weighted_conformal_widths(s_cal, w_cal, ratio(z(x))) if name == "rejected"
                       else np.full(len(r), q["mlp"])),
                      ("mlp_kmm_cp", e_m,
                       weighted_conformal_widths(s_cal, w_cal_kmm, kmm_ratio(z(x))) if name == "rejected"
                       else np.full(len(r), q["mlp"])))
        for bound, err, width in (("constant", e_c, np.full(len(r), q["const"])), *mlp_bounds,
                                  ("ensemble", e_e, q["ens"] * (sd_e + s0))):
            rows.append(dict(set=name, bound=bound, n=len(r), coverage=float((err <= width).mean()),
                             mean_width=float(width.mean()), infinite_width_frac=float(np.isinf(width).mean())))
    # gap theorem: action-shift Lipschitz estimate for the constant model, at intervened test steps
    S_e = np.linalg.norm(te["r_exec"][I] - mean, axis=1)
    S_r = np.linalg.norm(te["r_rej"][I] - mean, axis=1)
    L_hat = float(np.quantile(np.maximum(S_r - S_e, 0) / np.maximum(te["delta"][I], 1e-9), 0.95)) if I.any() else np.nan
    for r in rows:
        r.update(L_hat=L_hat, intervention_rate=float(I.mean()), mean_delta=float(te["delta"][I].mean()) if I.any() else np.nan)
    return rows


def job(task, lam, seed, n_train, n_test, out, source):
    tr = collect(task, lam, seed, n_train, source)
    te = collect(task, lam, seed + 500, n_test, source)
    np.savez_compressed(os.path.join(out, "raw", f"{task}_lam{lam}_s{seed}.npz"),
                        **{f"train_{k}": v for k, v in tr.items()}, **{f"test_{k}": v for k, v in te.items()})
    rows = analyse(tr, te, seed)
    for r in rows:
        r.update(task=task, shield=lam, seed=seed)
    print(f"done {task} lam {lam} seed {seed}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="?", choices=["live"])
    ap.add_argument("--tasks", nargs="+", default=["SafetyPointGoal1-v0", "SafetyCarGoal1-v0"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n-train", type=int, default=8000)
    ap.add_argument("--n-test", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="results/e1_sg")
    ap.add_argument("--source", default="results/e7b",
                    help="predictive-filter run directory containing models, closed-loop margins, and SAC policy")
    ap.add_argument("--live-task", choices=["SafetyPointGoal1-v0", "SafetyPointGoal2-v0", "SafetyCarGoal1-v0", "SafetyRacecarGoal2-v0"],
                    default="SafetyPointGoal1-v0")
    ap.add_argument("--live-seed", type=int, default=0)
    ap.add_argument("--live-steps", type=int, default=500)
    args = ap.parse_args()
    if args.mode == "live":
        from scripts.sg_view import run_live
        run_live(args.live_task, args.live_seed, args.live_steps)
        return
    os.makedirs(os.path.join(args.out, "raw"), exist_ok=True)
    jobs = [(t, lam, s, args.n_train, args.n_test, args.out, args.source)
            for t in args.tasks for lam in LAMS for s in args.seeds]
    with Pool(args.workers) as pool:
        rows = [r for rr in pool.starmap(job, jobs) for r in rr]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "rows.csv"), index=False)
    w = df.pivot_table(index=["task", "shield", "seed", "bound"], columns="set", values=["coverage", "mean_width"]).reset_index()
    w.columns = ["_".join(c).strip("_") for c in w.columns]
    # A valid conservative filter may make no interventions in a small smoke
    # run. Preserve that fact as NaN rather than failing the entire batch or
    # silently treating absent rejected actions as coverage zero.
    for col in ("coverage_executed", "coverage_rejected", "mean_width_executed", "mean_width_rejected"):
        if col not in w:
            w[col] = np.nan
    w["gap"] = w["coverage_executed"] - w["coverage_rejected"]
    w.to_csv(os.path.join(args.out, "gaps_per_seed.csv"), index=False)
    s = w.groupby(["task", "bound", "shield"])[["coverage_executed", "coverage_rejected", "gap", "mean_width_rejected"]].mean()
    s.to_csv(os.path.join(args.out, "summary.csv"))
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(s.to_string())
        print(df.groupby(["task", "shield"])[["L_hat", "intervention_rate", "mean_delta"]].mean().to_string())


if __name__ == "__main__":
    main()
