#!/bin/bash
# after_sims.sh -- when all 12 samples exist: far-track fit, its variants, two arms, P(wall)
cd /media/ucla/work/ntof_pass2/holistic3/xs/nosheet; until [ $(ls sim/*_n.txt | wc -l) -ge 12 ]; do sleep 10; done
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 WORK_DATA=/media/ucla/work PYTHONPATH=/home/dylan/PycharmProjects/nTof_x17; PY=/home/dylan/PycharmProjects/nTof_x17/.venv/bin/python
cd far; $PY -B -W ignore fit.py man_ns.csv _ns > fit_ns.log 2>&1; cp cache/simobs_ns.pkl cache/simobs.pkl; $PY -B -W ignore sysfit.py > sysfit_ns.log 2>&1; cd ..
$PY -B twoarm.py > twoarm.log 2>&1; $PY -B pwall_fit.py old > pw_old.log 2>&1; $PY -B pwall_fit.py new > pw_new.log 2>&1; echo ALL
