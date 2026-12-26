#!/bin/bash
# drive.sh : 4 processes over list.txt, skips existing outputs
source /cvmfs/sft.cern.ch/lcg/views/LCG_105/x86_64-el9-gcc13-opt/setup.sh; export OMP_NUM_THREADS=1; cd /tmp/dneff_lt; mkdir -p red
for k in 1 2; do xargs -a list.txt -P 4 -I{} sh -c 'nice timeout 2700 python3 /tmp/dneff_lt_reduce.py {} /tmp/dneff_lt/red >> log.txt 2>&1 </dev/null || echo FAIL {} >> log.txt'
done
echo ALLDONE >> log.txt
