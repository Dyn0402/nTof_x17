#!/bin/bash
# run.sh <tag> <n> <seed> <mode args...> : private Geant4 build with light sums (sim/<tag>_light.f32). ESCALE rows: 29 float32
source ~/Software/geant4/install/bin/geant4.sh; export LD_LIBRARY_PATH=$HOME/Software/root_6_40/lib:$LD_LIBRARY_PATH ESCALE=1
S=/media/ucla/work/ntof_pass2/holistic2/escale/g4/MX17_Full_Geant; cd /media/ucla/work/ntof_pass2/holistic2/escale/sim; T=$1; N=$2; SD=$3; shift 3
/usr/bin/time -f "TIME %U s %M kB" nice /tmp/escale_build/mx17_full_sim -t 1 -n $N -o ./$T -s $SD -g ArIso9010 "$@" --mechanics $S/data/geometry/ntof_mechanics_g4.csv --drift-gaps 26.7,31.4,27.7,29.1 --gas-pressure-torr 720.8 --compact > $T.log 2>&1
echo $N > ${T}_n.txt; rm -f ${T}_t0.root ${T}_t-*.root; grep -h "TIME" $T.log | tr '\n' ' '; echo $T done
