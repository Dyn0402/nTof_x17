#!/usr/bin/env bash
# About 12 minutes, at most 4 processes.  Output: $WORK_DATA/ntof_arm_b/
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=. OMP_NUM_THREADS=2 WORK_DATA=${WORK_DATA:-/media/ucla/work}
for s in cosmic_hits "beam_extract --jobs 4" "beam_maps --jobs 3" muons resolution maps checks; do echo "== $s"; .venv/bin/python -m ntof_scint_stack.arm_b.$s; done
