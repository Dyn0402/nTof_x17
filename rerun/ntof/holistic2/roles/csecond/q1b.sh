#!/bin/bash
# after queue 1: digitised C with the measured scatter of the prompt sharing (range in log/sigr, from scalib.py)
cd /media/ucla/work/ntof_pass2/holistic2/csecond; . ./env.sh
while [ ! -s b2_C_digi.parquet ] || [ ! -s log/sigr ]; do sleep 5; done
SIGR=$(cat log/sigr) $PY bench3.py C digis 1 220 > log/b2_C_digis.log 2>&1
