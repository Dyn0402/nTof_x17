#!/bin/bash
# cas.sh TAG VOLS N SEED Fe|Cu : capture cascades (main lines, intensities per 100 captures from memory, rounded; Fe list of role hard) born evenly in VOLS -> sim/TAG_singles.csv
cd /media/ucla/work/ntof_pass2/holistic4/moder/sim; source ~/Software/geant4/install/bin/geant4.sh; export LD_LIBRARY_PATH=$HOME/Software/root_6_40/lib:$LD_LIBRARY_PATH
Fe="7.631:28,7.646:24,7.279+0.352:5.5,6.019+1.613:9,5.920+1.725:9,6.381+1.260:0.8,4.810+2.830:1.6,4.218+3.430:4,4.4+2.1+1.1:10,3.4+2.6+1.6:8"
Cu="7.916:33,7.638+0.278:16,7.307+0.609:9,7.253+0.663:4,6.680+1.236:2,6.601+1.315:2,6.010+1.906:2,5.418+2.498:2,4.9+2.4+0.6:10,3.8+2.6+1.5:20"
/usr/bin/time -f "TIME %U s %M kB" timeout 1500 nice ~/.claude/jobs/22d6414e/tmp/hard/s/build/mx17_full_sim -t 1 -n $3 -o ./$1 -s $4 -g ArIso9010 --gamma-lines ${!5} --vol-source $2 --capsule-pose -12.2,-35,-5.7,-0.082,0.097 --mechanics /media/ucla/work/ntof_pass2/holistic3/room/model/mech_noplate.csv --drift-gaps 26.7,31.4,27.7,29.1 --gas-pressure-torr 720.8 --compact > $1.log 2>&1
grep -h "VOLSOURCE\|TIME\|FATAL\|left out\|rror" $1.log | tr '\n' ' '; echo $1
