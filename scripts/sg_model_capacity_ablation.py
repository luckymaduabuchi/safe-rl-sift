"""Test whether a larger executed-data residual model removes rejected-action miscalibration.

The calibration split and frozen rejected labels are identical for all capacities.
This distinguishes ``a weak residual MLP caused the gap`` from ``extra capacity
still cannot infer errors beyond shielded action support``.  It is an offline
calibration ablation, not a new control-performance claim.
"""
import argparse
import glob
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch
from torch import nn

from scripts.shield_calibration import conformal_q, split_episode_roles


def fit_network(x, y, width, depth, seed, iters=1000):
    torch.manual_seed(seed)
    layers, dim = [], x.shape[1]
    for _ in range(depth):
        layers.extend([nn.Linear(dim, width), nn.ReLU()])
        dim = width
    layers.append(nn.Linear(dim, y.shape[1]))
    net = nn.Sequential(*layers)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    X, Y = torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(y, dtype=torch.float32)
    for _ in range(iters):
        idx = torch.randint(0, len(X), (min(512, len(X)),))
        loss = ((net(X[idx]) - Y[idx]) ** 2).sum(-1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return lambda z: net(torch.as_tensor(z, dtype=torch.float32)).detach().numpy()


def one(path, alpha):
    tag = os.path.basename(path)[:-4]
    task, rest = tag.split("_lam", 1)
    shield, seed = rest.split("_s", 1)
    raw = np.load(path)
    tr = {k[6:]: raw[k] for k in raw.files if k.startswith("train_")}
    te = {k[5:]: raw[k] for k in raw.files if k.startswith("test_")}
    rng = np.random.default_rng(int(seed))
    fit, _, cal = split_episode_roles(tr["episode"], rng)
    X, R = tr["x_exec"], tr["r_exec"]
    mu, sd = X[fit].mean(0), X[fit].std(0) + 1e-6
    z = lambda x: (np.asarray(x, float) - mu) / sd
    I = np.asarray(te["intervened"], bool)
    if not I.any():
        return []
    out = []
    for label, width, depth in (("mlp_32x2", 32, 2), ("mlp_128x3", 128, 3)):
        model = fit_network(z(X[fit]), R[fit], width, depth, int(seed) + width)
        q = conformal_q(np.linalg.norm(R[cal] - model(z(X[cal])), axis=1), alpha)
        for split, x, r in (("executed", te["x_exec"], te["r_exec"]),
                            ("rejected", te["x_rej"][I], te["r_rej"][I])):
            err = np.linalg.norm(r - model(z(x)), axis=1)
            out.append(dict(task=task, shield=float(shield), seed=int(seed), model=label,
                            split=split, n=len(err), coverage=float((err <= q).mean()),
                            mean_error=float(err.mean()), interval_width=float(q), alpha=alpha,
                            capacity=f"{width}x{depth}",
                            protocol="same executed fit/calibration split and frozen rejected labels"))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--alpha", type=float, default=.10)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    if os.path.exists(args.out):
        ap.error("output already exists; use a new immutable path")
    files = sorted(glob.glob(os.path.join(args.source, "raw", "*.npz")))
    os.makedirs(args.out)
    with Pool(args.workers) as pool:
        rows = [row for result in pool.starmap(one, [(p, args.alpha) for p in files]) for row in result]
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(args.out, "rows.csv"), index=False)
    w = d.pivot_table(index=["task", "shield", "seed", "model"], columns="split",
                      values=["coverage", "mean_error", "interval_width"], aggfunc="first").reset_index()
    w.columns = ["_".join(c).strip("_") for c in w.columns]
    w["coverage_gap"] = w["coverage_executed"] - w["coverage_rejected"]
    w.to_csv(os.path.join(args.out, "per_seed.csv"), index=False)
    (w.groupby(["task", "shield", "model"], as_index=False)
      .mean(numeric_only=True).to_csv(os.path.join(args.out, "summary.csv"), index=False))
    print(f"wrote capacity ablation for {len(files)} frozen trajectories to {args.out}")


if __name__ == "__main__":
    main()
