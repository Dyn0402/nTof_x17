#!/bin/bash
# queue 2, continued: chamber A with fewer pairs (cross-check only; its factor agrees with 1)
cd /media/ucla/work/ntof_pass2/holistic2/csecond; . ./env.sh
while pgrep -f "bench2.py A run_116" >/dev/null; do sleep 5; done
$PY bench2.py A run_156 1 120 > log/b2_A_156.log 2>&1
$PY bench2.py A digi 1 120 > log/b2_A_digi.log 2>&1
