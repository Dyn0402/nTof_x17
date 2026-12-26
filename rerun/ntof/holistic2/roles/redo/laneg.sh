#!/usr/bin/env bash
# laneg.sh ARM -- the same-chamber steps with the code of main (gate = `gated`), late then all times
export ANA_=/media/dylan/data/x17/holistic2/redo/ana_r4g; . /media/ucla/work/ntof_pass2/holistic2/redo/env.sh; export CODE=$BIG/code2 PYTHONPATH=$BIG/code2; cd $CODE
for k in late all; do nice /usr/bin/time -f "TIME $1 $k %es" $PY $R/sc12.py $1 $k > $R/log/g_$1_$k.log 2>&1 || echo FAIL $1 $k; done; echo done $1
