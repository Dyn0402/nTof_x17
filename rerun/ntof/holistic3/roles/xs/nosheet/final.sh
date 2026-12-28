#!/bin/bash
# final.sh -- acceptances, function, final table for the outside share .15, .26 and flat between them; old 970 number is in xs/new
cd /media/ucla/work/ntof_pass2/holistic3/xs/nosheet/fin; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=/home/dylan/PycharmProjects/nTof_x17 WORK_DATA=/media/ucla/work SCALE=new M0=699.4 EM=.094 SH=.205 DSH=-.055; PY="/home/dylan/PycharmProjects/nTof_x17/.venv/bin/python -B"
$PY decays12.py > decays12.log 2>&1; $PY fibre_fn.py > fibre_fn.log 2>&1
run(){ M0=$1 SH=$2 DSH=$3 $PY final12.py > final_$4.log 2>&1; cp final12.csv final_$4.csv; cp final12_sens.csv sens_$4.csv; }
run 747.3 .15 0 lo; run 651.5 .26 0 hi; run 699.4 .205 -.055 span
