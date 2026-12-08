# Experiment catalog and rerun guide

This catalog is the authoritative inventory of experiments represented by the
repository's local result directories. It separates the current release-locked
10-seed protocol from earlier exploratory studies. Earlier studies remain useful
for development and ablation context, but they are not evidence for a final
claim unless rerun under a new frozen manifest.

## Current release-locked protocol

Run this on a new machine to independently reproduce the current 10-seed
research protocol:

```bash
conda env create -f environment.yml
conda activate safenav
bash scripts/reproduce_10seed_protocol.sh replication_001
```

It creates `runs/replication_001/MANIFEST.json` before running any study and
executes the following complete suites:

| Study | Conditions | Replicates | Output family |
| --- | --- | ---: | --- |
| E1 point-robot calibration | nominal, field, gain; unfiltered + four shield strengths; calibration ablations | 10 | `results/<tag>_e1/` |
| Predictive filtering | SafetyPointGoal1, SafetyPointGoal2, SafetyCarGoal1; SAC, fixed, predictive, closed-loop filters | 10 | `results/<tag>_safetygym/` |
| External calibration | SafetyPointGoal1 and SafetyCarGoal1; three shields and residual-bound comparators | 10 | `results/<tag>_e1_sg/` |
| Conventional CMDP baselines | the three external tasks; SACLag, PPOLag, CPO | 10 | `results/<tag>_omnisafe/` |
| Persistence study | point robot; fixed, adaptive, SIFT without support, SIFT, ARCS-SIFT; nominal/gain/field | 10 | `runs/<tag>_long_horizon_*/` |

The full protocol is intentionally multi-day. Preserve its manifest, command
log, raw `runs/`, raw `results/`, package versions, and hardware description.
The script refuses to overwrite an existing output tag.

## Earlier recorded studies

These are the historical experiments represented in `results/`. They can be
rerun with the current source, but are not byte-for-byte reproductions of the
original exploratory runs because they were not all created from the current
release manifest.

| Historical study | What was run | Recorded result family | Rerun entry point |
| --- | --- | --- | --- |
| Filter verification | deterministic and bounded-disturbance constraint checks | `verify_filters.csv` | `python -m scripts.verify_filters` |
| Safety audit | adversarial disturbance, boundary, clutter, and crossing scenarios | `safety_audit.csv` | `python -m scripts.safety_audit` |
| Failure detection | magnitude, drift-rate, and actuator-gain shifts | `failure_detection.csv` | `python -m scripts.failure_detection` |
| Pilot | 10 point-robot methods, 3 seeds, 60k steps | `pilot_*` | command below |
| Pilot stress and counterfactuals | uniform stress, mid-episode shifts, cloned rejected-action replay | `pilot_stress_*`, `counterfactual/` | train into `runs/pilot`, then `bash scripts/pipeline.sh` |
| Main point-robot study | nominal and gain; SAC, fixed, adaptive, ARCS, SIFT ablations; 10 seeds | `main/` | `bash scripts/main_study.sh` |
| ARCS-v2 and earlier long horizon | ARCS-v2 at 60k and four methods at 150k | `main/`, `long/` | `DEVICE=cpu bash scripts/followup.sh` |
| E3 SIFT mechanism | gain and field; SAC/fixed/adaptive/SIFT/SIFT-without-support; 3 seeds | `e3/` | commands below, then `bash scripts/e3_post.sh` |
| Recoverability | passage, dead-end, and wall-hug layouts | `e4/` | `python -m scripts.e4_recoverability` |
| Recovery-aware shielding | infeasibility-prone C3 scenarios | `c3/` | command below |
| Early Safety-Gymnasium filter study | macro-step, one-step filtering; 3 seeds | `e7/` | `python -m scripts.sg_validate --seeds 0 1 2 --out results/e7_reproduction` |
| Early predictive Safety-Gymnasium study | three tasks; predictive filters; 3 seeds | `e7b/` | `python -m scripts.sg_predictive --seeds 0 1 2 --out results/e7b_reproduction` |
| Early external calibration | PointGoal1 and CarGoal1; 3 seeds | `e1_sg/` | use the release-locked protocol above; it supersedes this study |
| OmniSafe exploratory baselines | SACLag, PPOLag, CPO and adjusted-SACLag variants | `omnisafe*`, `saclag_v4/` | `python -m scripts.omnisafe_runs --seeds 0 1 2 --out results/omnisafe_reproduction` |

### Pilot command

```bash
python -m scripts.run_experiments \
  --methods sac sac_lag fixed adaptive arcs arcs_nocontraction arcs_nofallback adaptive_empirical empirical nominal \
  --seeds 0 1 2 --out runs/pilot_reproduction --workers 3 \
  -- --steps 60000 --device cpu
python -m scripts.analyze runs/pilot_reproduction --out results/pilot_reproduction --reference fixed
```

### E3 command

```bash
for variant in gain field; do
  python -m scripts.run_experiments \
    --methods sac fixed adaptive sift_nosupport sift \
    --seeds 0 1 2 --out "runs/e3_${variant}" --workers 3 \
    -- --env-variant "$variant" --steps 60000 --device cpu
done
bash scripts/e3_post.sh
```

### C3 recovery command

```bash
python -m scripts.safety_audit --episodes 200 \
  --methods adaptive adaptive_rec arcs arcs2 fixed \
  --scenarios clutter start_on_obstacle start_on_wall adversarial \
  --out results/c3_reproduction/c3_recovery.csv
```

## Incomplete historical output

Do not report these as complete results: the current long-horizon gain and
field batches, and the large frozen OmniSafe grid, have partial artifacts.
Their completion state must be checked from their raw logs before analysis.
Archived OmniSafe files marked `collided` were corrupted by an earlier shared
log-directory issue and are retained only for provenance.
