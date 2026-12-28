#!/bin/bash
# pubq.sh -- 13 x 5e5 decays with the published capsule and 8 more x 5e5 with the drawn one, one process
cd /media/ucla/work/ntof_pass2/holistic3/second
for i in $(seq 0 12); do bash wraprun2.sh p12_$i 1.2 b12_pub.csv $((500+i)) 500000 --pub-capsule; [ $i -lt 9 ] && bash wraprun2.sh w09_$((4+i)) 0.9 b12_w09.csv $((404+i)) 500000; done
