"""One-off correction of saved evaluation CSVs: unfiltered methods (sac, sac_lag) were reported with
coverage = 1 and cert_fail_rate = 0 because the certificate check only ran when a filter existed.
They have no certificate, so both values are set to NaN.  Originals are archived first under
results/archive/v2_before_unfiltered_coverage_fix/.  Code fixed in safenav/wrappers.py and
safenav/evaluate.py; regression test: test_unfiltered_method_has_undefined_coverage."""
import glob
import os
import shutil

import numpy as np
import pandas as pd

UNFILTERED = {"sac", "sac_lag"}
ARCHIVE = "results/archive/v2_before_unfiltered_coverage_fix"


def main():
    patched = 0
    for path in sorted(glob.glob("results/**/*.csv", recursive=True)):
        if "archive" in path:
            continue
        df = pd.read_csv(path)
        cols = [c for c in ("coverage", "cert_fail_rate") if c in df.columns]
        if not cols or "method" not in df.columns:
            continue
        mask = df["method"].isin(UNFILTERED) & df[cols].notna().any(axis=1)
        if not mask.any():
            continue
        dest = os.path.join(ARCHIVE, os.path.relpath(path, "results"))
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        if not os.path.exists(dest):
            shutil.copy2(path, dest)
        df.loc[mask, cols] = np.nan
        df.to_csv(path, index=False)
        patched += 1
        print(f"patched {path}: {int(mask.sum())} rows")
    print(f"{patched} files patched; originals in {ARCHIVE}")


if __name__ == "__main__":
    main()
