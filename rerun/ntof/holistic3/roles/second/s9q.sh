#!/bin/bash
cd /media/ucla/work/ntof_pass2/holistic3/second; . ./env.sh
for i in $(seq 360); do pgrep -f "ovsil.py A" >/dev/null || break; sleep 5; done
$PY -W ignore s9dig.py A 3 2000 > log/s9A.log 2>&1
