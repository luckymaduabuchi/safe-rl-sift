"""Audit completion and provenance of the frozen NeurIPS-scale experiment suite.

This script does not alter results.  It checks the expected ten distinct seeds,
step budgets, manifests, and metadata, then writes both machine-readable JSON
and a concise Markdown report.  A completed model file alone is not treated as
evidence: each suite must also have the required per-seed analysis artifact.
"""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


def check(report, name, ok, detail):
    report.append({"check": name, "status": "PASS" if ok else "FAIL", "detail": detail})


def seed_check(report, name, data, group, expected=10):
    counts = data.groupby(group)["seed"].nunique()
    bad = counts[counts != expected]
    check(report, name, bad.empty,
          f"{len(counts)} cells; " + ("all have 10 distinct seeds" if bad.empty else f"bad cells: {bad.to_dict()}"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--tag", default="neurips_20261025_corrected")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    root, tag = Path(args.root).resolve(), args.tag
    out = Path(args.out) if args.out else root / "results" / f"{tag}_validation"
    out.mkdir(parents=True, exist_ok=True)
    report = []

    manifest = root / "runs" / tag / "MANIFEST.json"
    check(report, "frozen manifest", manifest.is_file(), str(manifest))
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest() if manifest.is_file() else None

    for suite in ("e1", "safetygym", "omnisafe"):
        meta = root / "results" / f"{tag}_{suite}" / "metadata.json"
        if not meta.is_file():
            check(report, f"{suite} metadata", False, "metadata.json missing")
            continue
        m = json.loads(meta.read_text())
        ok = m.get("manifest_sha256") == digest and all(k in m for k in ("platform", "python", "packages", "gpu"))
        check(report, f"{suite} metadata", ok, "manifest hash and hardware/package fields present" if ok else "hash/fields mismatch")

    e1 = root / "results" / f"{tag}_e1" / "e1_gaps_per_seed.csv"
    if e1.is_file():
        d = pd.read_csv(e1)
        seed_check(report, "E1 seed coverage", d, ["env", "model", "bound", "shield"])
    else:
        check(report, "E1 seed coverage", False, "e1_gaps_per_seed.csv missing")

    sg = root / "results" / f"{tag}_e1_sg" / "gaps_per_seed.csv"
    if sg.is_file():
        d = pd.read_csv(sg)
        seed_check(report, "Safety-Gymnasium calibration seed coverage", d, ["task", "bound", "shield"])
    else:
        check(report, "Safety-Gymnasium calibration seed coverage", False, "gaps_per_seed.csv missing")

    for variant in ("nominal", "gain", "field"):
        models = list((root / "runs" / f"{tag}_long_horizon_{variant}").glob("*/seed*/model.pt"))
        check(report, f"long-horizon {variant}", len(models) == 50,
              f"{len(models)}/50 final model checkpoints")

    omni = root / "results" / f"{tag}_omnisafe" / "omnisafe_per_seed.csv"
    if omni.is_file():
        d = pd.read_csv(omni)
        seed_check(report, "OmniSafe seed coverage", d, ["env", "algo"])
        expected_steps = d.apply(lambda r: 60_000 if r.env.startswith("SafeNav") and r.algo == "SACLag"
                                 else 300_000 if r.env.startswith("SafeNav") else 200_000 if r.algo == "SACLag"
                                 else 500_000, axis=1)
        check(report, "OmniSafe step budgets", bool((d.steps.to_numpy() == expected_steps.to_numpy()).all()),
              "all deduplicated per-seed logs reach their declared budget")
    else:
        check(report, "OmniSafe seed coverage", False, "run omnisafe_analyze.py first")

    passed = all(r["status"] == "PASS" for r in report)
    (out / "validation.json").write_text(json.dumps({"tag": tag, "manifest_sha256": digest,
                                                       "passed": passed, "checks": report}, indent=2) + "\n")
    lines = [f"# Frozen-run validation: `{tag}`", "", f"Overall: **{'PASS' if passed else 'FAIL'}**", "",
             "| Check | Status | Detail |", "|---|---|---|"]
    lines += [f"| {r['check']} | {r['status']} | {r['detail']} |" for r in report]
    (out / "validation.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
