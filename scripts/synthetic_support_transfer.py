"""Constructive non-vacuous check of the conditional support-transfer result.

This does not validate the theorem's premise on a real robot.  It supplies a
transparent synthetic regime in which the premise is true by construction and
the theorem's remainder is below one, separating mathematical non-vacuity from
the failed empirical premise audit in E1.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="results/synthetic_support_transfer")
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(100)))
    ap.add_argument("--n", type=int, default=10_000)
    ap.add_argument("--alpha", type=float, default=.10)
    args = ap.parse_args()
    if os.path.exists(args.out):
        ap.error(f"refusing to overwrite existing output: {args.out}")
    # Executed actions sit at observed support a=0; rejected candidates are at
    # a=Delta.  D_e=0 and D_r=Delta make D_r >= Delta/sigma-D_e exact for
    # sigma=1.  The residual m(a)=L*a has the theorem's Lipschitz constant L.
    L, sigma, delta, noise = .05, 1., .5, .01
    rows = []
    for seed in args.seeds:
        rng = np.random.default_rng(seed)
        xi = rng.uniform(-noise, noise, args.n)
        score_e = np.abs(xi)
        score_r = np.abs(L * delta + xi)
        q = float(np.quantile(score_e, 1 - args.alpha, method="higher"))
        beta = 2 * L * sigma / q
        d_e, d_r = np.zeros(args.n), np.full(args.n, delta)
        width_e, width_r = q * (1 + beta * d_e), q * (1 + beta * d_r)
        remainder = float((d_e > delta / (4 * sigma)).mean())
        rows.append(dict(seed=seed, L=L, sigma=sigma, delta=delta, q=q, beta=beta,
                         support_condition_fraction=float((d_r >= delta / sigma - d_e).mean()),
                         beta_condition=bool(beta >= 2 * L * sigma / q), remainder=remainder,
                         executed_coverage=float((score_e <= width_e).mean()),
                         rejected_coverage=float((score_r <= width_r).mean()),
                         lower_bound=float((score_e <= width_e).mean() - remainder)))
    os.makedirs(args.out)
    frame = pd.DataFrame(rows)
    frame.to_csv(os.path.join(args.out, "per_seed.csv"), index=False)
    frame.mean(numeric_only=True).to_frame("mean").to_csv(os.path.join(args.out, "summary.csv"))
    with open(os.path.join(args.out, "protocol.json"), "w") as f:
        json.dump(vars(args) | {"construction": "D_e=0, D_r=Delta, m(a)=L*a", "empirical_robot_validation": False}, f, indent=2)
    print(f"wrote {len(frame)} synthetic support-transfer trials to {args.out}")


if __name__ == "__main__":
    main()
