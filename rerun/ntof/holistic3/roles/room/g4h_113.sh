#!/bin/bash
# g4.sh <tag> <n> <seed> <emin eV> <emax eV> <target 3he|none|b4c> [options]: one local run of the room build -> sim/<tag>_{clu.root,tally.csv,flu.csv}
source ~/Software/geant4/install/bin/geant4.sh; export LD_LIBRARY_PATH=$HOME/Software/root_6_40/lib:$LD_LIBRARY_PATH
S=~/CLionProjects/MX17_Full_Geant_room; D=/media/ucla/work/ntof_pass2/holistic3/room; T=$1 N=$2 SD=$3 A=$4 B=$5 G=$6; shift 6; cd $D/sim
case $G in 3he) X="--capsule-pose -12.2,-35,-5.7,-0.082,0.097";; none) X="--slab Vac:1";; b4c) X="--slab B4C:2.5 --slab-radius 32 --slab-pos -33.2,-15,11.3";; esac
/usr/bin/time -f "TIME %U s user %M kB" nice ${EXE:-$S/build/mx17_full_sim} -t 1 -n $N -o ./$T -s $SD -g ArIso9010 --neutron $S/data/Final_evaluated_flux_Phase4_EAR2.root $S/data/ear2_profile_july2021_L19.3.root --beam-offset -2.2 -1.2 --gun-start-cm -79 \
 --emin $A --emax $B $X --al-cascade --ts --ts-h --score --mechanics $S/data/geometry/ntof_mechanics_g4.csv --drift-gaps 26.7,31.4,27.7,29.1 --gas-pressure-torr 720.8 "$@" > ../logs/$T.log 2>&1
grep -h "TIME\|Run Summary\|RoomBuilder" ../logs/$T.log | tr '\n' ' '; echo $T
