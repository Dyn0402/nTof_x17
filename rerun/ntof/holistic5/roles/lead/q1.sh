#!/bin/bash
cd /media/ucla/work/ntof_pass2/holistic5/lead
(for i in 1 2 3 4; do echo "in_$i 500000 10$i 2 1e5 none r3_0709_ins.txt"; echo "out_$i 500000 20$i 2 1e5 none r3_0709_ins.txt --room-drop stack"; done; for i in 5 6 7 8; do echo "in_$i 500000 10$i 2 1e5 none r3_0709_ins.txt"; done) | xargs -P 3 -L 1 ./g4l.sh
echo ALLDONE
