#!/bin/bash
# apply the patch to a temporary clone (removed at the end), run the repo tests, the B denominator check, the reader check and the rebuild of three sub-runs
set -euo pipefail
HERE=/media/ucla/work/ntof_pass2/holistic2/ref_tables; . $HERE/env.sh; T=$(mktemp -d /tmp/ref_tables.XXXXXX); trap 'rm -rf $T' EXIT
git clone -q --shared /home/dylan/PycharmProjects/nTof_x17 $T/r; cd $T/r; git apply --check $HERE/patch/ref_tables.patch; git apply $HERE/patch/ref_tables.patch; echo APPLIED on $(git rev-parse --short HEAD)
export PYTHONPATH=$T/r; $PY -m pytest -q sept26_prelim_analysis/tests 2>&1 | tail -1
$PY - <<'P'
from sept26_prelim_analysis import pass1_tracks as P
for a in 'ABCD': d=P.denominators([26,35,50,74],arm=a); print(a,'pulses',d.pulses[0],(d.n_arm_all/d.n_arm).round(4).tolist())
P
cd $HERE; $PY use.py 2>&1 | grep -v Warn
REPO_DIR=$T/r bash $HERE/rebuild3.sh $HERE/r4_check 2>&1 | grep -o "tracks_run[^ ]*\|'b_ambiguous[^,]*\|'b_gated[^,]*"
$PY - <<'P'
import pandas as pd
for s in ('run_116_stat090_0000','run_79_stat090_0008','run_162_stat090_0000'): a,b=[pd.read_parquet(f'{d}/tracks_{s}.parquet') for d in ('r4_fixed','r4_check')]; print(s,'rebuild reproduces r4_fixed:',a.equals(b))
P
