#!/bin/bash
# gsrc.sh <tag> <vertex volume> <E MeV> <n> [E:w list]: single isotropic gammas from a place, all singles written
cd /media/ucla/work/ntof_pass2/holistic/early/sim; source ~/Software/geant4/install/bin/geant4.sh; export LD_LIBRARY_PATH=$HOME/Software/root_6_40/lib:$LD_LIBRARY_PATH; S=../g4/MX17_Full_Geant; export EARLY_ALL=1
nice /tmp/early_build2/mx17_full_sim -t 1 -n $4 -o ./$1 -s 6$RANDOM -g ArIso9010 --gamma-lines $3:1 --pair-vertex-lib ../vtx3.csv --pair-vertex-vol $2 --capsule-pose -12.2,-35,-5.7,-0.082,0.097 --mechanics $S/data/geometry/ntof_mechanics_g4.csv --drift-gaps 26.7,31.4,27.7,29.1 --gas-pressure-torr 720.8 --compact > $1.log 2>&1; rm -f ${1}_t0.root; echo $1 done >> src.log
