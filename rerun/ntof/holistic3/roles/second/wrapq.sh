#!/bin/bash
# wrapq.sh -- queue: waits for the muon digitisation, then 16 x 5e5 (1.9 mm) and 8 x 5e5 (0.9 mm) with 2 processes
cd /media/ucla/work/ntof_pass2/holistic3/second; . ./env.sh
for i in $(seq 720); do pgrep -f "mudigi.py [AC]" >/dev/null || break; sleep 10; done
(echo "$PY -W ignore fdigi.py C 1500 0"; echo "$PY -W ignore fdigi.py C 1500 1500"; for i in $(seq 0 7); do echo "bash wraprun.sh w19_$((2*i)) 1.9 b12_w19.csv $((300+2*i)) 500000"; echo "bash wraprun.sh w19_$((2*i+1)) 1.9 b12_w19.csv $((301+2*i)) 500000"; echo "bash wraprun.sh w09_$i 0.9 b12_w09.csv $((400+i)) 500000"; done) | xargs -P 2 -I{} bash -c "{}"
