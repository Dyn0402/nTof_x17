#!/bin/bash
# full chain, at most 8 worker processes; restartable (finished files are skipped)
cd /media/ucla/work/ntof_pass2/holistic/digi; . ./env.sh
for c in "real 300 1" "digi 300 1" "shared 300 1" "real 150 0.5" "digi 150 0.5"; do set -- $c
 for a in A C; do [ -f out/done_bench_${a}_$1_$3 ] || { $PY bench.py $a $1 8 $2 $3 >> log/bench.log 2>&1 && touch out/done_bench_${a}_$1_$3; }; done; done
$PY digi.py A 4 >> log/digi_A.log 2>&1 & $PY digi.py C 4 >> log/digi_C.log 2>&1 & wait; echo finished >> log/run_all.log
