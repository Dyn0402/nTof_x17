#!/bin/bash
# dec.sh <nuclide> <Z:A> <tag> <LV prefix> <n> <seed>: decays at rest, uniform by mass in the volumes, simroom's binary and options (al28.sh) -> sim/<nuclide>_<tag>_singles.csv
source ~/Software/geant4/install/bin/geant4.sh; export LD_LIBRARY_PATH=$HOME/Software/root_6_40/lib:$LD_LIBRARY_PATH
S=/media/ucla/work/ntof_pass2/holistic/simroom/g4/MX17_Full_Geant; T=$1_$3; cd /media/ucla/work/ntof_pass2/holistic2/lifetime/r2/sim
/usr/bin/time -f "TIME %U s user %M kB" nice /tmp/simroom_build6/mx17_full_sim -t 1 -n $5 -o ./$T -s $6 -g ArIso9010 --ion $2 --vol-source $4 --capsule-pose -12.2,-35,-5.7,-0.082,0.097 --mechanics $S/data/geometry/ntof_mechanics_g4.csv --drift-gaps 26.7,31.4,27.7,29.1 --gas-pressure-torr 720.8 --compact > $T.log 2>&1
grep -h "VOLSOURCE\|TIME\|FATAL" $T.log | tr '\n' ' '; echo $T; rm -f ${T}_t0.root
