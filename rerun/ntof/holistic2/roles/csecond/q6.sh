#!/bin/bash
while [ ! -s ptinj_C_run_116.parquet ]; do sleep 3; done
bash ana.sh scalib.py C 150 > log/scalib_C.log 2>&1; bash ana.sh kern.py C run_116 120 > log/kern_C.log 2>&1
