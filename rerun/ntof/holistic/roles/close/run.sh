#!/bin/bash
# run.sh <tag> <n> <seed> <pixe 0|1> : 12B decays in the capsule's CFRP, private build of close/g4 (simroom's copy + PIXE switch), compact output, then g4red.py
source ~/Software/geant4/install/bin/geant4.sh; export LD_LIBRARY_PATH=$HOME/Software/root_6_40/lib:$LD_LIBRARY_PATH; [ "$4" = 1 ] && export X17_PIXE=1 || unset X17_PIXE
S=/media/ucla/work/ntof_pass2/holistic/close/g4/MX17_Full_Geant; cd /media/ucla/work/ntof_pass2/holistic/close/sim
/usr/bin/time -f "TIME %U s %M kB" nice /tmp/close_build/mx17_full_sim -t 1 -n $2 -o ./$1 -s $3 -g ArIso9010 --ion 5:12 --pair-vertex-lib $S/data/geometry/b12_cfrp_ear2.csv --pair-vertex-vol He3Cap_CFRP --mechanics $S/data/geometry/ntof_mechanics_g4.csv --drift-gaps 26.7,31.4,27.7,29.1 --gas-pressure-torr 720.8 --compact $5 > $1.log 2>&1
grep -h "TIME\|PIXE" $1.log | tr '\n' ' '; echo $1; ls -la $1*
