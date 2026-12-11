"""Write an explicit scope audit for the empirical shielded-transfer theorem check.

The existing E1 audit estimates a finite-sample proxy for Theorem 1(a).  It does
not identify the metric constant required by Theorem 1(b), nor does it verify
the sufficient support inequality.  This script makes that distinction a
machine-readable release artifact so a paper cannot accidentally overstate it.
"""
import argparse
import os

import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--theory-check", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    d = pd.read_csv(args.theory_check)
    required = {"env", "shield", "seed", "action_shift", "bound_1a", "bound_holds"}
    missing = required - set(d.columns)
    if missing:
        ap.error(f"theory-check file is missing columns: {sorted(missing)}")
    g = d.groupby(["env", "shield"], as_index=False).agg(
        cells=("seed", "nunique"),
        mean_action_shift=("action_shift", "mean"),
        mean_empirical_proxy_bound_1a=("bound_1a", "mean"),
        proxy_bound_holds_fraction=("bound_holds", "mean"),
    )
    g["theorem_1a_status"] = "empirical proxy only (estimated L and score density)"
    g["theorem_1b_status"] = "not audited: metric constant and sufficient support inequality unavailable"
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    g.to_csv(args.out, index=False)
    print(f"wrote scope audit for {len(g)} environment/shield cells to {args.out}")


if __name__ == "__main__":
    main()
