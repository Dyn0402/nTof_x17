#!/bin/bash
# wrapq3.sh -- 1.9 mm (13 more x 5e5) and 0.9 mm (4 x 5e5), one process
cd /media/ucla/work/ntof_pass2/holistic3/second
for i in 1 2 3 4 5 6 7; do bash wraprun.sh w19_$i 1.9 b12_w19.csv $((300+i)) 500000; done; for i in 0 1; do bash wraprun.sh w09_$i 0.9 b12_w09.csv $((400+i)) 500000; done
for i in 8 9 10 11 12 13; do bash wraprun.sh w19_$i 1.9 b12_w19.csv $((300+i)) 500000; done;  for i in 2 3; do bash wraprun.sh w09_$i 0.9 b12_w09.csv $((400+i)) 500000; done
