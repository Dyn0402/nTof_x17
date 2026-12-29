#!/bin/bash
# g4.sh <tag> <n> <seed> <emin> <emax> <3he|none|b4c> [options]: room run as production (baseline without rear sheet), local 11.4.3
source ~/Software/geant4-11.4.3/bin/geant4.sh; export LD_LIBRARY_PATH=$HOME/Software/root_6_40/lib:$LD_LIBRARY_PATH
S=~/CLionProjects/MX17_Full_Geant_room; M=/media/ucla/work/ntof_pass2/holistic3/room/model; D=/media/ucla/work/ntof_pass2/holistic4/hard; T=$1 N=$2 SD=$3 A=$4 B=$5 G=$6; shift 6; cd $D/sim
case $G in 3he) X="--capsule-pose -12.2,-35,-5.7,-0.082,0.097 --wrap-mm 2.0 --room $M/room_0801_np.txt";; none) X="--slab Vac:1 --no-ls --july 10.25,4,-2 --room $M/room_0709_np.txt";; b4c) X="--slab B4C:2.5 --slab-radius 30.25 --slab-pos -23,-28,1.3 --room $M/r3_b4n.txt";; esac
/usr/bin/time -f "TIME %U s user %e wall %M kB" nice ${EXE:-$S/build/mx17_full_sim} -t 1 -n $N -o ./$T -s $SD -g ArIso9010 --neutron $S/data/Final_evaluated_flux_Phase4_EAR2.root $S/data/ear2_profile_july2021_L19.3.root --beam-offset -2.2 -1.2 --gun-start-cm -79 \
 --emin $A --emax $B $X --al-cascade --ts --ts-h --score --mechanics $M/mech_noplate.csv --drift-gaps 26.7,31.4,27.7,29.1 --gas-pressure-torr 720.8 "$@" > ../logs/$T.log 2>&1
grep -h "TIME\|Run Summary\|left out" ../logs/$T.log | tr '\n' ' '; echo $T
