#!/bin/bash
# cas.sh TAG VOLS N SEED : 35Cl(n,g) cascades (main ones, intensities per 100 captures from memory of CapGam, rounded) from VOLS -> sim/TAG_singles.csv
cd /media/ucla/work/ntof_pass2/holistic4/hard/sim; source ~/Software/geant4/install/bin/geant4.sh; export LD_LIBRARY_PATH=$HOME/Software/root_6_40/lib:$LD_LIBRARY_PATH
L="7.790+0.788:8,7.414+1.165:10,6.978+1.601:2.2,6.628+1.951:4.5,6.620+1.959:5,6.620+0.794+1.165:2.7,6.111+0.517+1.951:13,6.111+0.517+0.786+1.165:7,5.903+2.676:1.1,5.715+2.864:5.3,5.517+1.898+1.165:1.7,4.980+3.600:2.5,4.980+2.435+1.165:2.5,4.440+2.970+1.165:3,2.9+2.8+1.7+1.165:15,3.4+3.2+1.95:15"
/usr/bin/time -f "TIME %U s %M kB" timeout 1500 nice ~/.claude/jobs/22d6414e/tmp/hard/s/build/mx17_full_sim -t 1 -n $3 -o ./$1 -s $4 -g ArIso9010 --gamma-lines $L --vol-source $2 --capsule-pose -12.2,-35,-5.7,-0.082,0.097 --mechanics /media/ucla/work/ntof_pass2/holistic3/room/model/mech_noplate.csv --drift-gaps 26.7,31.4,27.7,29.1 --gas-pressure-torr 720.8 --compact > $1.log 2>&1
grep -h "VOLSOURCE\|TIME\|FATAL" $1.log | tr '\n' ' '; echo $1; wc -l $1_singles.csv
