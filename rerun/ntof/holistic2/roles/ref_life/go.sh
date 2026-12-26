#!/bin/bash
# go.sh tag n seed ion : decays from the capsule wrap at the production pose, escale's binary (light sums, 29 float32 per arm row)
source ~/Software/geant4/install/bin/geant4.sh; export LD_LIBRARY_PATH=$HOME/Software/root_6_40/lib:$LD_LIBRARY_PATH ESCALE=1
S=/media/ucla/work/ntof_pass2/holistic2/escale/g4/MX17_Full_Geant; cd /media/dylan/data/x17/holistic2/ref_life/sim; T=$1
/usr/bin/time -f "TIME %U s %M kB" nice /tmp/escale_build/mx17_full_sim -t 1 -n $2 -o ./$T -s $3 -g ArIso9010 --ion $4 --pair-vertex-lib /media/ucla/work/ntof_pass2/holistic2/geant/b12/b12_cfrp_ear2_pose1226.csv --pair-vertex-vol He3Cap_CFRP --capsule-pose -15.2,-35,-8.1,-0.020,0.111 --mechanics $S/data/geometry/ntof_mechanics_g4.csv --drift-gaps 26.7,31.4,27.7,29.1 --gas-pressure-torr 720.8 --compact > $T.log 2>&1
echo $2 > ${T}_n.txt; echo $T done
