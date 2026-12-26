#!/bin/bash
while pgrep -f "ptfetch.py$|q3.sh|kern.py" >/dev/null; do sleep 3; done
bash ana.sh scalib.py C 120 > log/scalib_C.log 2>&1; touch log/scalib_done
