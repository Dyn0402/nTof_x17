#!/bin/bash
# dec38.sh TAG VOLS N SEED : 38Cl decays at rest, uniform by mass in VOLS (daughters excluded) -> sim/TAG_singles.csv
cd /media/ucla/work/ntof_pass2/holistic4/hard/sim; MECH=/media/ucla/work/ntof_pass2/holistic3/room/model/mech_noplate.csv; source ~/Software/geant4/install/bin/geant4.sh; export LD_LIBRARY_PATH=$HOME/Software/root_6_40/lib:$LD_LIBRARY_PATH

/usr/bin/time -f "TIME %U s %M kB" timeout 1200 nice ~/.claude/jobs/22d6414e/tmp/hard/s/build/mx17_full_sim -t 1 -n $3 -o ./$1 -s $4 -g ArIso9010 --ion 17:38 --vol-source $2 --capsule-pose -12.2,-35,-5.7,-0.082,0.097 --mechanics $MECH --drift-gaps 26.7,31.4,27.7,29.1 --gas-pressure-torr 720.8 --compact > $1.log 2>&1
grep -h "VOLSOURCE\|TIME\|FATAL" $1.log
