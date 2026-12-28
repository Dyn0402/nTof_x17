#!/bin/bash
# lxplus driver: two processes at low priority; list = "run maxentries"
source /cvmfs/sft.cern.ch/lcg/views/LCG_105/x86_64-el9-gcc13-opt/setup.sh
cd /tmp/dneff_flight; export OMP_NUM_THREADS=1
xargs -P 2 -L 1 sh -c 'nice timeout 3000 python3 lx_fine.py $0 $1 /tmp/dneff_flight/out </dev/null >>log.txt 2>&1 || echo FAIL $0 >>log.txt' < $1
echo DONE >> log.txt
