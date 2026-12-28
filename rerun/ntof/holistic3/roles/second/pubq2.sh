#!/bin/bash
# pubq2.sh -- the rest of pubq.sh from the other end with 3 processes once s9dig A is done; a lock folder per tag stops double work
cd /media/ucla/work/ntof_pass2/holistic3/second
for i in $(seq 2000); do pgrep -f "s9dig.py A" >/dev/null || break; sleep 5; done
pkill -f "s9dig.py C"; sleep 2; . ./env.sh; (setsid nohup $PY -W ignore s9dig.py C 2 600 >> log/s9C.log 2>&1 &)
(for i in $(seq 12 -1 3); do echo "p12_$i 1.2 b12_pub.csv $((500+i)) 500000 --pub-capsule"; [ $i -ge 5 ] && [ $i -le 8 ] && echo "w09_$((4+i)) 0.9 b12_w09.csv $((404+i)) 500000"; done) | xargs -P 2 -L 1 bash wraprun2.sh
