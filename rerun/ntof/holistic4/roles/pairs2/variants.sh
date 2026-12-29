#!/bin/bash
# variants of the frozen model, after the signal region was opened: one line each -> log/v_*.log, model2_sum_v*.csv
cd /media/ucla/work/ntof_pass2/holistic4/pairs2; . ./env.sh
$PY -W ignore model2.py look tag=_vgauss kind=gauss s=.052 > log/v_gauss.log 2>&1
X17_SCINT_CAL=old $PY -W ignore model2.py look tag=_voldcal > log/v_oldcal.log 2>&1
$PY -W ignore model2.py look tag=_vD dfac=.72 > log/v_D.log 2>&1
$PY -W ignore model2.py look tag=_vf12 f12=.10,.55,.93 > log/v_f12.log 2>&1
$PY -W ignore model2.py look tag=_vs38 s=.038 > log/v_s38.log 2>&1
$PY -W ignore model2.py look tag=_vs48 s=.048 > log/v_s48.log 2>&1
