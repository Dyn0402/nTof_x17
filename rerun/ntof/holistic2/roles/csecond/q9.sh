#!/bin/bash
# after the interruption of 04:05: misfit test on C again (same seeds), then run_156 of A; two worker processes
cd /media/ucla/work/ntof_pass2/holistic2/csecond; . ./env.sh
$PY bench4.py C digim 2 220 900 > log/b2_C_digim.log 2>&1
$PY bench2.py A run_156 2 120 > log/b2_A_156.log 2>&1
