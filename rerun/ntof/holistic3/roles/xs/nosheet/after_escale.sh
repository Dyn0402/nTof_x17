#!/bin/bash
# after_escale.sh -- waits for escale's samples, then two refits (even runs, with and without the 2.2 MeV step) and the new table
cd /media/ucla/work/ntof_pass2/holistic3/xs/nosheet; until grep -q ESCALE_DONE escale_run.log; do sleep 10; done; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 WORK_DATA=/media/ucla/work PYTHONPATH=/home/dylan/PycharmProjects/nTof_x17 POSE=ns; PY=/home/dylan/PycharmProjects/nTof_x17/.venv/bin/python; cd escale
nice timeout 3000 $PY -B joint.py even > even.log 2>&1; nice timeout 3000 $PY -B joint.py even u_h=0 > even_uh0.log 2>&1; $PY -B newtable.py > newtable.log 2>&1; cat newtable.log; tail -3 even.log
