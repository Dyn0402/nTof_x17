#!/bin/bash
source /cvmfs/sft.cern.ch/lcg/views/LCG_105/x86_64-el9-gcc13-opt/setup.sh
cd /tmp; export OMP_NUM_THREADS=1; mkdir -p /tmp/dneff_early
xargs -P 3 -L 1 sh -c 'nice timeout 2400 python3 /tmp/x17early.py $0 $1 /tmp/dneff_early </dev/null >>/tmp/dneff_early/log.txt 2>&1 || echo FAIL $0 >>/tmp/dneff_early/log.txt' < /tmp/x17early_list.txt
echo DONE >> /tmp/dneff_early/log.txt
