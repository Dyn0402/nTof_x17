#!/bin/bash
# digitisation (3+3 processes) then half-charge overlays (6); restartable, finished parts are skipped
cd /media/ucla/work/ntof_pass2/holistic/digi; . ./env.sh
$PY digi.py A 3 >> log/digi_A.log 2>&1 & $PY digi.py C 3 >> log/digi_C.log 2>&1 & wait
for c in "real 150 0.5" "digi 150 0.5"; do set -- $c
 for a in A C; do [ -f out/done_bench_${a}_$1_$3 ] || { $PY bench.py $a $1 6 $2 $3 >> log/bench.log 2>&1 && touch out/done_bench_${a}_$1_$3; }; done; done
echo finished >> log/run_all.log
