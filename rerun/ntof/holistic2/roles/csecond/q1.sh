#!/bin/bash
# queue 1: chamber C (real runs, then digitised), queue 2: chamber A
cd /media/ucla/work/ntof_pass2/holistic2/csecond; . ./env.sh
while pgrep -f "bench2.py C run_116" >/dev/null; do sleep 5; done
$PY bench2.py C run_156 1 220 > log/b2_C_156.log 2>&1
$PY bench2.py C digi 1 220 > log/b2_C_digi.log 2>&1
