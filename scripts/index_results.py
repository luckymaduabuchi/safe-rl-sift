"""Write results/INDEX.md: every saved result file with its size, date, and what produced it."""
import fnmatch
import os
import time

DESCRIPTIONS = [
    ("results/verify_filters.*", "scripts/verify_filters.py: learning-free filter checks (scripted policies x disturbance scales)"),
    ("results/safety_audit.*", "scripts/safety_audit.py: guarantee audit (adversarial, boundary starts, clutter, crossings between samples)"),
    ("results/failure_detection.*", "scripts/failure_detection.py: scripted policies, mid-episode misspecification"),
    ("results/pilot_curves.png", "scripts/analyze.py: pilot learning curves"),
    ("results/pilot_summary.*", "scripts/analyze.py: pilot summary table"),
    ("results/pilot_per_seed.csv", "scripts/analyze.py: per-seed metrics (pilot)"),
    ("results/pilot_vs_*.csv", "scripts/analyze.py: bootstrap CI + Welch test vs the reference method (pilot)"),
    ("results/pilot_analysis.txt", "scripts/analyze.py: console output (pilot)"),
    ("results/pilot_stress*", "safenav.evaluate: trained pilot policies under persistent disturbance scaling"),
    ("results/pilot_failure_detection*", "safenav.evaluate: trained pilot policies, mid-episode shifts (detection, calibration)"),
    ("results/main_*", "main experiment (10 seeds, long runs)"),
    ("results/vs_adaptive/*", "scripts/analyze.py: main experiment vs the adaptive filter"),
    ("results/stress/*", "first stress test (18 pilot policies, before metric fixes)"),
    ("results/pilot_stress.csv", "first stress test, combined (before metric fixes)"),
    ("results/archive/v2_before_unfiltered_coverage_fix/*", "archived CSVs before unfiltered methods' coverage was set to NaN (scripts/fix_unfiltered_coverage.py)"),
    ("results/archive/v1_before_metric_fixes/*", "archived first versions (before the wall-clip / detection-denominator fixes and ARCS backup)"),
    ("results/e1/raw/*", "scripts/shield_calibration.py: raw transitions + counterfactual (cloned) outcomes per condition"),
    ("results/e1/e1_rows.csv", "scripts/shield_calibration.py: coverage per condition / model / bound / set / support bin"),
    ("results/e1/e1_summary.csv", "scripts/shield_calibration.py: pivot summary"),
    ("results/e1/e1_gaps*.csv", "scripts/e1_analyze.py: calibration gap executed vs rejected"),
    ("results/e1/e1_slopes.csv", "scripts/e1_analyze.py: gap slope vs shield strength (bootstrap CI)"),
    ("results/e1/e1_support_bins.csv", "scripts/e1_analyze.py: coverage by support-distance bin"),
    ("results/e1/e1_gap.png", "scripts/e1_analyze.py: gap vs shield strength figure"),
    ("results/e1_run.log", "console log of the E1 run"),
    ("results/counterfactual/*", "scripts/counterfactual.py: cloned-simulator replay of rejected actions (trained runs)"),
    ("results/pipeline.log", "scripts/pipeline.sh: pipeline log"),
    ("results/e1/e1_ensemble*", "scripts/e1_ensemble.py: support-aware vs conformalised deep-ensemble bound on E1 data"),
    ("results/e1/e1_theory_check*", "scripts/e1_theory_check.py: empirical check of the gap theorem (selection / action shift, L_hat)"),
    ("results/c3/*", "scripts/safety_audit.py --methods ... : recovery-aware shielding on infeasibility-prone scenarios (C3)"),
    ("results/main/*ens_shield*", "deep-ensemble shield baseline (10 seeds): counterfactual, stress, comparisons"),
    ("results/main/*arcs_sift*", "ARCS-SIFT (adaptive conformal inference) post-processing"),
    ("results/e4/*", "scripts/e4_recoverability.py: passage / dead-end / wall-hug layouts"),
    ("results/e7/*", "scripts/sg_validate.py: Safety-Gymnasium macro-step one-step filters (E7)"),
    ("results/e7b/*", "scripts/sg_predictive.py: predictive multi-step filter on 3 Safety-Gymnasium tasks (E7b)"),
    ("results/omnisafe/*", "scripts/omnisafe_runs.py: OmniSafe reference PPOLag / SACLag (default configs)"),
    ("results/omnisafe_adjusted*", "scripts/omnisafe_runs.py --adjusted-sac: budget-adjusted OmniSafe SACLag on our task"),
    ("results/archive/omnisafe_adjusted_seed0_collided/*", "archived: seed-0 OmniSafe logs corrupted by a shared run folder"),
    ("results/long/*", "scripts/followup.sh: 150k-step runs (5 seeds)"),
    ("results/e1_sg/*", "scripts/sg_calibration.py: shield-induced miscalibration with natural model error (Safety-Gymnasium)"),
    ("results/psf_diag/*", "scripts/psf_diagnose.py: why the predictive filter rejects (learning-free)"),
    ("results/e7b/closed_loop_errors_*", "scripts/psf_closed_loop_errors.py: open- vs closed-loop backup prediction error"),
    ("results/e7b/e7c_comparisons.csv", "closed-loop-margin predictive filter vs fixed / conformal (training)"),
    ("results/saclag_v4/*", "SAC-Lagrangian v4 pilot (PID + ensemble UCB cost critic)"),
    ("runs/*/*/seed*/config.json", "training configuration"),
    ("runs/*/*/seed*/train.csv", "per-episode training log"),
    ("runs/*/*/seed*/eval.csv", "periodic evaluation log"),
    ("runs/*/*/seed*/transitions.npz", "every training transition: proposed/executed action, prediction, observation, residual"),
    ("runs/*/*/seed*/model.pt", "trained agent"),
    ("runs/*/*/seed*/stdout.log", "training console log"),
    ("runs/*/*/*/seed*/*", "diagnostic runs (SAC-Lagrangian)"),
]


def describe(path):
    for pat, text in DESCRIPTIONS:
        if fnmatch.fnmatch(path, pat):
            return text
    return ""


def main():
    files = []
    for root in ("results", "runs"):
        for dirpath, _, names in os.walk(root):
            if "code_snapshot" in dirpath:
                continue
            for n in names:
                p = os.path.join(dirpath, n)
                files.append((p, os.path.getsize(p), os.path.getmtime(p)))
    files.sort()
    lines = ["# Results index", "",
             f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python -m scripts.index_results`. "
             f"{len(files)} files.", "",
             "| File | Size | Modified | Produced by / contents |", "|---|---|---|---|"]
    for p, size, mtime in files:
        sz = f"{size / 1e6:.1f} MB" if size > 1e6 else f"{size / 1e3:.0f} kB"
        lines.append(f"| `{p}` | {sz} | {time.strftime('%Y-%m-%d %H:%M', time.localtime(mtime))} | {describe(p)} |")
    os.makedirs("results", exist_ok=True)
    with open("results/INDEX.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"indexed {len(files)} files -> results/INDEX.md")


if __name__ == "__main__":
    main()
