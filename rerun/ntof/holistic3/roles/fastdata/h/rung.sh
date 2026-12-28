#!/bin/bash
# run.sh TAG N SEED SRC(D|P|S|C) SHEET(w|n): Geant4 11.4.3, w = with rear sheet, n = without
source ~/Software/geant4-11.4.3/bin/geant4.sh; export ESCALE=1; F=/media/ucla/work/ntof_pass2/holistic3/fastdata; cd $F/h/sim; T=$1
[ $5 = w ] && M=$F/g4/MX17_Full_Geant/data/geometry/ntof_mechanics_g4.csv || M=$F/h/mech_nosheet.csv
if [ $4 = C ]; then K="--pair-vertex-lib /media/dylan/data/x17/holistic2/yield/b12_pose1225.csv --pair-vertex-vol He3Cap_CFRP --capsule-pose -12.2,-35,-5.7,-0.082,0.097"
else export SLABPOSE=-27.4,-28,0.4 SLABFRAME=32.6,44,0.95; K="--pair-vertex-lib $F/h/sim/$4.csv --pair-vertex-vol Slab --slab B4C:2.4 --slab-radius 30.25 --no-ts"; fi
nice timeout 5000 /tmp/fd_g4_1143/mx17_full_sim -t 1 -n $2 -o ./$T -s $3 -g ArIso9010 --gamma-lines 0.4776:1 $K --mechanics $M --drift-gaps 26.7,31.4,27.7,29.1 --gas-pressure-torr 720.8 --compact > $T.log 2>&1
r=$?; echo $2 > ${T}_n.txt; echo $T done $r $(date +%T) left out: $(grep -c "left out" $T.log) $(grep -i "mechanics" $T.log | grep -vi "left out\|overlap" | tail -1 | cut -c1-160)
