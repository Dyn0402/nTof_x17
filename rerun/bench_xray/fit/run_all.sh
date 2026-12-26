#!/bin/bash
# all rows, 5 processes: points, muons, injections (logs in $WORK_DATA/nTof_x17/bench_xray/fit/log)
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; L=${WORK_DATA:-/media/ucla/work}/nTof_x17/bench_xray/fit; mkdir -p $L/log; P=../../../.venv/bin/python
$P run_points.py A1 5 > $L/log/points_A1.log 2>&1
$P inject.py A1 model 160 5 > $L/log/inj_A1_model.log 2>&1
$P inject.py A1 data 160 5 > $L/log/inj_A1_data.log 2>&1
for r in A2 B C D A3 E; do $P run_muons.py $r 5 > $L/log/muons_$r.log 2>&1; $P run_points.py $r 5 > $L/log/points_$r.log 2>&1; done
