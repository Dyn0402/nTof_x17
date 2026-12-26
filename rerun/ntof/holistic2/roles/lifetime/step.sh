#!/bin/bash
# step.sh -- pull new reductions and rebuild the small tables
cd /media/ucla/work/ntof_pass2/holistic2/lifetime; export OMP_NUM_THREADS=1; PY=/home/dylan/PycharmProjects/nTof_x17/.venv/bin/python
rsync -aq --exclude='*.tmp.npz' lxplus:/tmp/dneff_lt/red/ red/; rsync -aq lxplus:/tmp/dneff_lt/b4c/ b4c/; $PY ev.py; $PY singles.py; $PY gainoff.py > gainoff.log; $PY cube.py > cube.log; ls red | wc -l
