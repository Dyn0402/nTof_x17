#!/bin/bash
# wrapq4.sh -- second process of wrapq3, from the other end, starts when fdigi is done
cd /media/ucla/work/ntof_pass2/holistic3/second
for i in $(seq 720); do pgrep -f "fdigi.py C" >/dev/null || break; sleep 10; done
for i in 3 2; do bash wraprun.sh w09_$i 0.9 b12_w09.csv $((400+i)) 500000; done; for i in 13 12 11 10 9 8; do bash wraprun.sh w19_$i 1.9 b12_w19.csv $((300+i)) 500000; done
