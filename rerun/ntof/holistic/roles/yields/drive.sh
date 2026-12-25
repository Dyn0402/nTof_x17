#!/bin/bash
source /cvmfs/sft.cern.ch/lcg/views/LCG_105/x86_64-el9-gcc13-opt/setup.sh
cd /tmp; export OMP_NUM_THREADS=1
xargs -a /tmp/x17yields_list.txt -P 2 -L 1 bash -c 'nice timeout 1800 python3 /tmp/x17yields_reduce.py $0 $1 /tmp/dneff_yields >> /tmp/dneff_yields/log.txt 2>&1 || echo FAIL $0 >> /tmp/dneff_yields/log.txt'
echo DONE >> /tmp/dneff_yields/log.txt
