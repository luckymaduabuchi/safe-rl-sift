#!/usr/bin/env bash
# Rerun only the current 10-seed NeurIPS research protocol.
# It does not invoke older pilots, stress audits, or course-project pipelines.
exec bash "$(dirname "$0")/reproduce_full_protocol.sh" "$@"
