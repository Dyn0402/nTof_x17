#!/bin/bash
# after the refit of Runs 1 and 2: muons with the same treatment, then the low-voltage sub-runs (find, muons, points, refit)
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; L=${WORK_DATA:-/media/ucla/work}/nTof_x17/bench_xray/fit; P=../../../.venv/bin/python
while pgrep -f "refit.py A[12] drop.T loose" > /dev/null; do sleep 3; done
CLIP=drop $P run_muons.py A1 5 > $L/log/muons2_A1.log 2>&1; CLIP=drop $P run_muons.py A2 5 > $L/log/muons2_A2.log 2>&1
A="AL455 AL460 AL465 AL470 AL475 AL480 AL485"; B="BL450 BL455 BL460 BL465 BL470 BL475 BL480 BL485"
$P low.py find $A $B > $L/log/find_low.log 2>&1
for r in $A $B; do CLIP=drop $P run_muons.py $r 5 > $L/log/muons2_$r.log 2>&1; $P run_points.py $r 5 > $L/log/points_$r.log 2>&1; $P refit.py $r drop+T loose > $L/log/refit_$r.log 2>&1; done; echo done > $L/log/low_done.log
