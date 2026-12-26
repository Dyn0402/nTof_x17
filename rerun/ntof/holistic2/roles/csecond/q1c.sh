#!/bin/bash
# after queue 1: digitised C tracks with C's measured misfit added
cd /media/ucla/work/ntof_pass2/holistic2/csecond; . ./env.sh
while [ ! -s b2_C_digi.parquet ]; do sleep 5; done
$PY bench4.py C digim 1 220 900 > log/b2_C_digim.log 2>&1
