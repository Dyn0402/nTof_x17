#!/usr/bin/env bash
# laneh.sh -- after both laneg: time slices, then sc_events, sc_phys, sc_cmp of DOWNSTREAM with the code of main
export ANA_=/media/dylan/data/x17/holistic2/redo/ana_r4g; . /media/ucla/work/ntof_pass2/holistic2/redo/env.sh; export CODE=$BIG/code2 PYTHONPATH=$BIG/code2; cd $CODE
until grep -q "^done" $R/log/laneg_A.log && grep -q "^done" $R/log/laneg_C.log; do sleep 5; done
for a in A C; do nice /usr/bin/time -f "TIME %es %MkB" $PY $R/slices.py $a > $R/log/slices_$a.log 2>&1 || echo FAIL slices $a; done
for s in sc_events sc_phys sc_cmp; do JOBS=1 nice bash rerun/ntof/PASS1_DOWNSTREAM.sh $s > $R/log/h_$s.log 2>&1 || echo FAIL $s; done; echo done
