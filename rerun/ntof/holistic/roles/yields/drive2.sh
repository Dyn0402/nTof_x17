#!/bin/bash
source /cvmfs/sft.cern.ch/lcg/views/LCG_105/x86_64-el9-gcc13-opt/setup.sh
cd /tmp; export OMP_NUM_THREADS=1; L=/tmp/dneff_yields/log.txt
( while read r n; do nice timeout 1800 python3 /tmp/x17yields_zero.py $r 0 /tmp/dneff_yields < /dev/null >> $L 2>&1 || echo FAIL zero $r >> $L; done < /tmp/x17yields_zlist.txt; while read r n; do [ -f /tmp/dneff_yields/pairs_$r.npz ] || { nice timeout 1800 python3 /tmp/x17yields_reduce.py $r $n /tmp/dneff_yields </dev/null >> $L 2>&1 || echo FAIL $r >> $L; } ; done < <(tac /tmp/x17yields_list.txt) ) &
while read r n; do nice timeout 1800 python3 /tmp/x17yields_reduce.py $r $n /tmp/dneff_yields </dev/null >> $L 2>&1 || echo FAIL $r >> $L; done < /tmp/x17yields_list.txt
wait; echo DONE >> $L
