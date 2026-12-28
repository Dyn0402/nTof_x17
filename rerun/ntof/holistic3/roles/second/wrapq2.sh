#!/bin/bash
# wrapq2.sh -- after fdigi: 12 x 5e5 decays with the 1.9 mm wrap, then 4 x 5e5 with 0.9 mm, 2 processes
cd /media/ucla/work/ntof_pass2/holistic3/second
for i in $(seq 720); do pgrep -f "fdigi.py C" >/dev/null || break; sleep 10; done
(for i in $(seq 0 11); do echo "w19_$i 1.9 b12_w19.csv $((300+i)) 500000"; done; for i in 0 1 2 3; do echo "w09_$i 0.9 b12_w09.csv $((400+i)) 500000"; done) | xargs -P 2 -L 1 bash wraprun.sh
