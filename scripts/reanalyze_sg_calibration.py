"""Reanalyse immutable Safety-Gymnasium calibration trajectories with new comparators."""
import argparse
import glob
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

from scripts.sg_calibration import analyse


def one(path):
    tag = os.path.basename(path)[:-4]
    task, shield = tag.split("_lam")[0], tag.split("_lam")[1].split("_s")[0]
    seed = int(tag.rsplit("_s", 1)[1])
    raw = np.load(path)
    train = {k[6:]: raw[k] for k in raw.files if k.startswith("train_")}
    test = {k[5:]: raw[k] for k in raw.files if k.startswith("test_")}
    rows = analyse(train, test, seed)
    for row in rows:
        row.update(task=task, shield=float(shield), seed=seed)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="existing E1-SG directory containing raw/*.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.source, "raw", "*.npz")))
    with Pool(args.workers) as pool:
        rows = [row for result in pool.imap_unordered(one, files) for row in result]
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(args.out, "rows.csv"), index=False)
    w = d.pivot_table(index=["task", "shield", "seed", "bound"], columns="set",
                      values=["coverage", "mean_width"], aggfunc="first").reset_index()
    w.columns = ["_".join(x).strip("_") for x in w.columns]
    w["gap"] = w.coverage_executed - w.coverage_rejected
    w.to_csv(os.path.join(args.out, "gaps_per_seed.csv"), index=False)
    print(f"wrote {len(d)} rows from {len(files)} immutable raw trajectory files", flush=True)


if __name__ == "__main__":
    main()
