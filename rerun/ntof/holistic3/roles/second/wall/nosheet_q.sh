#!/bin/bash
# nosheet_q.sh -- two processes: 12B classes for P(wall|plastic), then 13 x 5e5 decays drawn (n09_*, seeds 400+i) and published (n12_*, seeds 500+i) capsule, all without the rear sheet, same seeds as with it
cd /media/ucla/work/ntof_pass2/holistic3/second; b=/tmp/second_g4/src/data/geometry/b12_w09.csv
(echo "wall/run3.sh pl0n wl_plastic.csv 9121 60000"; echo "wall/run3.sh c0n b12_w09.csv 9101 200000"; echo "wall/run3.sh liq0n wl_liquid.csv 9122 150000"; echo "wall/run3.sh ves0n wl_lsvessel.csv 9123 100000"; echo "wall/run3.sh wall0n wl_wall.csv 9111 60000"; echo "wall/run3.sh cham0n wl_chamber.csv 9112 60000"; echo "wall/run3.sh c1n b12_w09.csv 9102 300000"
for i in $(seq 0 12); do echo "wraprun3.sh n09_$i 0.9 b12_w09.csv $((400+i)) 500000"; echo "wraprun3.sh n12_$i 1.2 b12_pub.csv $((500+i)) 500000 --pub-capsule"; done) | xargs -P 2 -L 1 bash
echo ALLDONE
