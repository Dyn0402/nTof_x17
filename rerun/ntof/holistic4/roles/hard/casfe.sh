#!/bin/bash
# cas.sh TAG VOLS N SEED : 56Fe(n,g) cascades (main ones, intensities per 100 captures from memory of CapGam, rounded) from VOLS -> sim/TAG_singles.csv
cd /media/ucla/work/ntof_pass2/holistic4/hard/sim; source ~/Software/geant4/install/bin/geant4.sh; export LD_LIBRARY_PATH=$HOME/Software/root_6_40/lib:$LD_LIBRARY_PATH
L="7.631:28,7.646:24,7.279+0.352:5.5,6.019+1.613:9,5.920+1.725:9,6.381+1.260:0.8,4.810+2.830:1.6,4.218+3.430:4,4.4+2.1+1.1:10,3.4+2.6+1.6:8"
/usr/bin/time -f "TIME %U s %M kB" timeout 1500 nice ~/.claude/jobs/22d6414e/tmp/hard/s/build/mx17_full_sim -t 1 -n $3 -o ./$1 -s $4 -g ArIso9010 --gamma-lines $L --vol-source $2 --capsule-pose -12.2,-35,-5.7,-0.082,0.097 --mechanics /media/ucla/work/ntof_pass2/holistic3/room/model/mech_noplate.csv --drift-gaps 26.7,31.4,27.7,29.1 --gas-pressure-torr 720.8 --compact > $1.log 2>&1
grep -h "VOLSOURCE\|TIME\|FATAL" $1.log | tr '\n' ' '; echo $1; wc -l $1_singles.csv
