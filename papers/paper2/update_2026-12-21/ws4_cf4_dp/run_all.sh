#!/bin/bash
# run_all.sh -- WS4: refit the 13 known-angle rows of chamber E at their Magboltz D_p (results/gas_dp.json) and at the
# pass's 0.020, 300 planes per view per row (the pass cuts), locally from the adler32-verified copy of the FEU 03 files.
# Two rows (run63 d625, run60 ov11) also get D_p 0.0045, 0.0070, 0.010 to show how the slope depends on D_p near the gas
# value (the run-60 mixture and the Magboltz D_T uncertainties).  Inputs: fetch_inputs.py (EOS -> $WORK_DATA/paper2_update/ws4/).
# Outputs: $WORK_DATA/paper2_update/ws4/refit/<key>.parquet (copied to results/refit/ in the repo, 1.4 MB), then summarize.py.
set -u
REPO=$(cd "$(dirname "$0")/../../../.." && pwd)
L=${WORK_DATA:-/media/ucla/work}/paper2_update/ws4
PY=$REPO/.venv/bin/python
HERE=$REPO/papers/paper2/update_2026-12-21/ws4_cf4_dp
NMAX=${NMAX:-300}; JOBS=${JOBS:-12}
mkdir -p $L/refit $L/tmp $L/logs
for key in run62_rot25_ladder__d600 run62_rot25_ladder__d700 run63_rot25__d575 run63_rot25__d675 run60_flush__ov01 \
           run60_flush__ov07 run60_flush__ov08 run60_flush__ov09 run60_flush__ov12 run60_flush__ov13 run60_flush__ov14 \
           run63_rot25__d625 run60_flush__ov11; do
  dp=$($PY -c "import json;print(round(json.load(open('$HERE/results/gas_dp.json'))['rows']['$key']['Dp'],5))")
  dps="0.020,$dp"
  case $key in run63_rot25__d625|run60_flush__ov11) dps="$dps,0.0045,0.0070,0.010";; esac
  [ -s $L/refit/$key.parquet ] && { echo "skip $key"; continue; }
  $PY $HERE/cf4_dp_refit.py $key --runs $L/runs --bundle $L/bundle/calib_bundle --pass-dir $L/pass \
     --dps $dps --nmax $NMAX --jobs $JOBS --work $L/tmp --out $L/refit/$key.parquet > $L/logs/$key.log 2>&1
  echo "$key rc=$? $(tail -1 $L/logs/$key.log | cut -c1-120)"
done
echo ALL DONE
