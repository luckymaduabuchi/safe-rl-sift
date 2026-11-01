#!/usr/bin/env bash
# Independently rerun the complete frozen research protocol on a new machine.
#
# Usage:
#   conda activate safenav
#   bash scripts/reproduce_full_protocol.sh [release-tag]
#
# This creates a new immutable source snapshot, then runs E1, the external
# Safety-Gymnasium suite, conventional CMDP baselines, and the 300k-step
# persistence experiment under nominal, gain, and field dynamics.  Outputs are
# written under runs/<tag>* and results/<tag>* and are never overwritten.
set -euo pipefail

cd "$(dirname "$0")/.."
ROOT="$(pwd -P)"
PY="${PYTHON:-python}"
TAG="${1:-reproduction_$(date -u +%Y%m%d_%H%M%S)}"
SNAP="$ROOT/runs/$TAG/code_snapshot"

command -v "$PY" >/dev/null || {
  echo "Python executable not found: $PY" >&2
  exit 2
}

"$PY" -m scripts.freeze_release --tag "$TAG"
PYTHON="$PY" bash scripts/neurips_scaleup.sh all "$SNAP"
ENV_VARIANTS="nominal gain field" PYTHON="$PY" \
  bash scripts/long_horizon_sift.sh "$SNAP"

echo "Complete protocol finished for release tag: $TAG"
