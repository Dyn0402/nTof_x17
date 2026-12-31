#!/bin/bash
# run.sh <tag> <first> <last> <loops> <seed> [options] -> out/<tag>_t0.root ; flash charge in the chambers (as flashlink/run.sh, own build with --flash-ps-turn/axis/mode)
B=~/.claude/jobs/22d6414e/tmp/flashbeam/m; W=/media/ucla/work/ntof_pass2/holistic9/flashbeam; cd $W/out
. ~/Software/geant4-11.4.3/bin/geant4.sh; export LD_LIBRARY_PATH=$HOME/Software/root_6_40/lib:$LD_LIBRARY_PATH
T=$1 A=$2 Z=$3 L=$4 S=$5; shift 5; PS=${PS:-/media/ucla/work/nTof_x17/gamma_flash/g4/hall_ps/station_ps.txt}
/usr/bin/time -f "TIME %e s %M kB" nice timeout 9000 $B/build/mx17_full_sim -n $(( (Z-A)*L )) -t 1 -s $S -g ArIso9010 -o ./$T --flash-ps $PS --flash-ps-range $A $Z --drift-gaps 26.7,31.4,27.7,29.1 --gas-pressure-torr 720.8 --flash-ps-nokill --flash-ps-h0 1968.5 --mechanics /media/ucla/work/ntof_pass2/holistic3/room/model/mech_noplate.csv --al-cascade "$@" > $T.log 2>&1; echo $T $(tail -1 $T.log)
