#!/usr/bin/env bash
# run_chain.sh -- the map and quality chain (run_r3_chain.sh) on a pass-2 v(t) view, at the distance it was built with.
#   run_chain.sh 30.1|35.1 <dir with stage3_vt> <number of tables>
set -euo pipefail
cd "$(dirname "$0")/../../.."
export X17_W_STRIP=${1:?W_STRIP}; D=${2:?dir}; N=${3:?tables}
export WORK_DATA=${WORK_DATA:-/media/ucla/work}
.venv/bin/python - "$D/stage3_vt" <<'PY'
import glob, json, os, sys
w = {json.load(open(f))['geometry']['w_strip_mm'] for f in glob.glob(sys.argv[1] + '/*.meta.json')}
assert w == {float(os.environ['X17_W_STRIP'])}, f'view built with W_STRIP {w}, asked for {os.environ["X17_W_STRIP"]}'
PY
P=$D SRC_VT=$D/stage3_vt TRAIN=$D/train REBUILD_TRAIN=1 REBUILD_LINES=1 LINES_DIR=$D/lines ANA=$D/map MAP_OUT=$D/map/angle_map.json \
  VTMAP=$D/vtmap FINAL=$D/final FIT=1 N_TABLES=$N CENSOR_ARGS="--canon rerun/ntof/ledger_canon_pass2.json --stage2 $WORK_DATA/ntof_pass2/stage2" \
  QUALITY_ARGS="--canon rerun/ntof/ledger_canon_pass2.json --low-charge r28 --b-box-cut" bash rerun/ntof/improve/run_r3_chain.sh
