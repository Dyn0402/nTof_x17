#!/bin/bash
# after the point download: kernel test on C, then on A, each with queue 2 paused
while pgrep -f "ptfetch.py$" >/dev/null; do sleep 5; done
bash ana.sh kern.py C run_116 120 > log/kern_C.log 2>&1
