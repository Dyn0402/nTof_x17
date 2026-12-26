#!/bin/bash
cd /media/ucla/work/ntof_pass2/holistic2/csecond; . ./env.sh
$PY bench2.py A run_116 1 220 > log/b2_A_116.log 2>&1
$PY bench2.py A run_156 1 220 > log/b2_A_156.log 2>&1
$PY bench2.py A digi 1 220 > log/b2_A_digi.log 2>&1
