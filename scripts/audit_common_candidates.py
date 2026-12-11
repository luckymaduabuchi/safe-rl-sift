"""Audit whether calibration methods were scored on common frozen candidates.

This is intentionally a provenance audit, not a new statistical test.  For the
offline Safety-Gymnasium calibration study, every method should be scored on the
same ``test_x_rej``/``test_r_rej`` labels from each immutable trajectory.  The
closed-loop frontier is different: its rejected set is endogenous to each
method's interventions and must be reported as such.

Example:
  python -m scripts.audit_common_candidates \
    --raw-source results/neurips_20261025_corrected_e1_sg \
    --rows results/neurips_20261109_kmm_safetygym/rows.csv \
    --out results/neurips_20261109_kmm_safetygym/common_candidate_audit.csv
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd


def parse_tag(path):
    tag = os.path.basename(path)[:-4]
    task, rest = tag.split("_lam", 1)
    shield, seed = rest.split("_s", 1)
    return task, float(shield), int(seed)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-source", required=True, help="directory containing raw/*.npz")
    ap.add_argument("--rows", required=True, help="reanalysis rows.csv with set/bound/n columns")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = pd.read_csv(args.rows)
    required = {"task", "shield", "seed", "bound", "set", "n"}
    missing = required - set(rows.columns)
    if missing:
        ap.error(f"{args.rows} is missing columns: {sorted(missing)}")

    audit = []
    for path in sorted(glob.glob(os.path.join(args.raw_source, "raw", "*.npz"))):
        task, shield, seed = parse_tag(path)
        raw = np.load(path)
        required_raw = {"test_x_rej", "test_r_rej", "test_intervened"}
        if not required_raw <= set(raw.files):
            raise ValueError(f"{path} lacks rejected-action test labels")
        n_labels = int(np.asarray(raw["test_intervened"], bool).sum())
        g = rows[(rows.task == task) & (np.isclose(rows.shield.astype(float), shield)) &
                 (rows.seed.astype(int) == seed) & (rows["set"] == "rejected")]
        method_counts = g.groupby("bound")["n"].first()
        audit.append(dict(
            task=task, shield=shield, seed=seed,
            frozen_rejected_labels=n_labels,
            methods=";".join(sorted(method_counts.index.astype(str))),
            method_count=len(method_counts),
            minimum_reported_n=int(method_counts.min()) if len(method_counts) else 0,
            maximum_reported_n=int(method_counts.max()) if len(method_counts) else 0,
            all_methods_use_same_labels=bool(len(method_counts) and (method_counts == n_labels).all()),
            label_source="immutable test_x_rej/test_r_rej; never used for fitting or tuning",
        ))
    out = pd.DataFrame(audit)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    out.to_csv(args.out, index=False)
    if not len(out) or not out.all_methods_use_same_labels.all():
        raise SystemExit("common-candidate audit failed; inspect " + args.out)
    print(f"verified {len(out)} immutable trajectories; every listed method uses the same rejected labels")


if __name__ == "__main__":
    main()
