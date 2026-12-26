#!/bin/bash
while pgrep -f "bash q6.sh" >/dev/null; do sleep 3; done
bash ana.sh ptinj.py C run_116 3 > log/pt_C.log 2>&1
