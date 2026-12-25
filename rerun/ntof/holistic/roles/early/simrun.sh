#!/bin/bash
# run.sh <b12|n|n_hi|notgt|b4c> <tag> <n> <seed> [extra options]: private Geant4 build, compact output in sim/
source ~/Software/geant4/install/bin/geant4.sh; export LD_LIBRARY_PATH=$HOME/Software/root_6_40/lib:$LD_LIBRARY_PATH
H=/media/ucla/work/ntof_pass2/holistic/early; S=$H/g4/MX17_Full_Geant; M=$1; T=$2; N=$3; SD=$4; shift 4; cd $H/sim
B="--neutron $S/data/Final_evaluated_flux_Phase4_EAR2.root $S/data/ear2_profile_july2021_L19.3.root --al-cascade --beam-offset -6.2 -5.7 --tkill-ms 100"; P="--capsule-pose -12.2,-35,-5.7,-0.082,0.097"
case $M in
 b12) A="--ion 5:12 --pair-vertex-lib $S/data/geometry/b12_cfrp_ear2.csv --pair-vertex-vol He3Cap_CFRP";;
 n)   A="$B $P --emin 0.001 --emax 2";;
 n_hi) A="$B $P --emin 2 --emax 100000";;
 notgt) A="$B --slab Vac:1 --emin 0.001 --emax 2 --ts-h";;
 b4c) A="$B --slab B4C:2.5 --slab-radius 25 --emin 0.001 --emax 2 --ts-h";;
esac
/usr/bin/time -f "TIME %U s user %M kB" nice ${B_:-/tmp/early_build}/mx17_full_sim -t 1 -n $N -o ./$T -s $SD -g ArIso9010 $A --mechanics $S/data/geometry/ntof_mechanics_g4.csv --drift-gaps 26.7,31.4,27.7,29.1 --gas-pressure-torr 720.8 --compact "$@" > $T.log 2>&1
grep -h "TIME\|Run Summary" $T.log | tr '\n' ' '; echo $T
