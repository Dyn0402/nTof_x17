#!/bin/bash
# run_queue.sh -- the CPU part of ws7, one 14-worker pool at a time (the desktop has 16 cores): the Y-view floor toy with the RC
# spreading in the generation (ladder.py FD_GENRC=1), then the SPS CO2 rows refitted at the gas Dp (d550 was run first, alone).
cd "$(dirname "$0")/../../../.." || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
W=${WORK_DATA:-/media/ucla/work}
while pgrep -f 'sps_gasdp_refit.py --rows run57_rot25_co2__d550' >/dev/null; do sleep 3; done
export FD_AUDIT=$W/paper2_hits/bundles FD_BASIS=pass FD_PLACE=ig FD_VIEW=y FD_GENRC=1
for d in det3 det2; do
  .venv/bin/python rerun/model_audit/followups/fd_floor_realism/ladder.py job --det $d --rungs L1,L8 --angles 3,9,16 --n 1500 \
    --jobs 14 --out $W/paper2_update/ws7/ytoy_rc || exit 1
done
echo YTOY_DONE $(date +%T)
.venv/bin/python papers/paper2/update_2026-12-21/ws7_followup/sps_gasdp_refit.py --jobs 14 \
  --rows run57_rot25_co2__d700,run59_co2__co2,run57_rot25_co2__d600,run57_rot25_co2__d650 || exit 1
echo REFIT_DONE $(date +%T)
