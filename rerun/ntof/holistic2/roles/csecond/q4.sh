#!/bin/bash
# after the kernel test: xy-offset test, X-ray points onto C and onto A (each with queue 2 paused)
while [ ! -e log/scalib_done ]; do sleep 5; done
bash ana.sh dttest.py A 200 > log/dt_A.log 2>&1; bash ana.sh dttest.py C 200 > log/dt_C.log 2>&1
bash ana.sh ptinj.py C run_116 3 > log/pt_C.log 2>&1
while [ ! -s b2_A_run_116_donors.parquet ]; do sleep 20; done
bash ana.sh ptinj.py A run_116 3 > log/pt_A.log 2>&1
