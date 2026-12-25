#!/bin/bash
# run.sh <iso|far|axis> <TRIGY mm> <tag> <n> <seed> <E MeV>: gammas through the set-up -> <tag>_t0.root
source ~/Software/geant4/install/bin/geant4.sh; export LD_LIBRARY_PATH=$HOME/Software/root_6_40/lib:$LD_LIBRARY_PATH; cd /media/ucla/work/ntof_pass2/holistic/pairs/g4; S=MX17_Full_Geant; O=/media/ucla/work/ntof_pass2/holistic/trigger/gsim
TRIGSRC=$1 TRIGY=$2 /tmp/trig_g4_build/mx17_full_sim -t 1 -n $4 -o $O/$3 -s $5 -g ArIso9010 --single gamma $6 90 0 --mechanics $S/data/geometry/ntof_mechanics_g4.csv --drift-gaps 26.7,31.4,27.7,29.1 --gas-pressure-torr 720.8 > $O/$3.log 2>&1
