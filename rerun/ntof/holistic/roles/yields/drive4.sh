#!/bin/bash
source /cvmfs/sft.cern.ch/lcg/views/LCG_105/x86_64-el9-gcc13-opt/setup.sh
cd /tmp; export OMP_NUM_THREADS=1; mkdir -p /tmp/dneff_yields/z2; L=/tmp/dneff_yields/log.txt
while read r n; do nice timeout 900 python3 /tmp/x17yields_zero2.py $r 0 /tmp/dneff_yields/z2 </dev/null >> $L 2>&1 || echo FAIL zero $r >> $L; done < /tmp/x17yields_zlist.txt
echo DONE4 >> $L
