# Experiment catalog and rerun guide

This is the complete inventory of experiment families represented by this
project. It distinguishes the release-locked 10-seed work from earlier
exploration. Only a newly frozen rerun can support a final paper claim.

## Current 10-seed protocol

```bash
conda env create -f environment.yml
conda activate safenav
bash scripts/reproduce_10seed_protocol.sh replication_001
```

This creates a manifest and runs: E1 point-robot calibration across nominal,
field, and gain dynamics; 10-seed predictive filtering on SafetyPointGoal1,
SafetyPointGoal2, and SafetyCarGoal1; external calibration; SACLag, PPOLag,
and CPO; and 300k-step persistence studies across nominal/gain/field. Results
are saved below `runs/replication_001*` and `results/replication_001*`.

## Historical experiment families

| Study | Recorded output | Rerun command / entry point |
| --- | --- | --- |
| Filter verification | `verify_filters.csv` | `python -m scripts.verify_filters` |
| Filter visualization | `visualize/{trajectories.png,filters.gif,verify_summary.png}` | `python -m scripts.visualize_filters` |
| Safety audit | `safety_audit.csv` | `python -m scripts.safety_audit` |
| Failure detection | `failure_detection.csv` | `python -m scripts.failure_detection` |
| 3-seed pilot | `pilot_*` | command below |
| Pilot stress and cloned counterfactuals | `pilot_stress_*`, `counterfactual/` | train into `runs/pilot`, then `bash scripts/pipeline.sh` |
| Main point-robot study | `main/` | `bash scripts/main_study.sh` |
| ARCS-v2 and older long-horizon study | `main/`, `long/` | `DEVICE=cpu bash scripts/followup.sh` |
| E3 SIFT mechanism, gain + field | `e3/` | commands below, then `bash scripts/e3_post.sh` |
| Recoverability layouts | `e4/` | `python -m scripts.e4_recoverability` |
| C3 recovery-aware shielding | `c3/` | command below |
| Early Safety-Gymnasium one-step filtering | `e7/` | `python -m scripts.sg_validate --seeds 0 1 2 --out results/e7_reproduction` |
| Early predictive Safety-Gymnasium | `e7b/` | `python -m scripts.sg_predictive --seeds 0 1 2 --out results/e7b_reproduction` |
| Early external calibration | `e1_sg/` | superseded by the current 10-seed protocol |
| OmniSafe exploration | `omnisafe*`, `saclag_v4/` | `python -m scripts.omnisafe_runs --seeds 0 1 2 --out results/omnisafe_reproduction` |

### Pilot

```bash
python -m scripts.run_experiments \
  --methods sac sac_lag fixed adaptive arcs arcs_nocontraction arcs_nofallback adaptive_empirical empirical nominal \
  --seeds 0 1 2 --out runs/pilot_reproduction --workers 3 \
  -- --steps 60000 --device cpu
python -m scripts.analyze runs/pilot_reproduction --out results/pilot_reproduction --reference fixed
```

### E3

```bash
for variant in gain field; do
  python -m scripts.run_experiments \
    --methods sac fixed adaptive sift_nosupport sift \
    --seeds 0 1 2 --out "runs/e3_${variant}" --workers 3 \
    -- --env-variant "$variant" --steps 60000 --device cpu
done
bash scripts/e3_post.sh
```

### C3

```bash
python -m scripts.safety_audit --episodes 200 \
  --methods adaptive adaptive_rec arcs arcs2 fixed \
  --scenarios clutter start_on_obstacle start_on_wall adversarial \
  --out results/c3_reproduction/c3_recovery.csv
```

## Provenance warnings

The historical folders contain useful records, but some were exploratory and
some OmniSafe logs marked `collided` are corrupted. The current long-horizon
gain/field and large frozen OmniSafe grids are incomplete until their raw logs
show every requested seed and budget. Do not report incomplete or corrupted
output as results.
