#!/bin/bash
# g4s.sh <tag> <n> <seed> <3he|none|b4c> <room> : full room, beam neutrons 5 meV - 2 eV, records every scatter place and capture history (SCATLOG) -> sim/<tag>.scatlog[.scat]
source ~/Software/geant4-11.4.3/bin/geant4.sh; export LD_LIBRARY_PATH=$HOME/Software/root_6_40/lib:$LD_LIBRARY_PATH
S=~/CLionProjects/MX17_Full_Geant_room; M=/media/ucla/work/ntof_pass2/holistic3/room/model; D=/media/ucla/work/ntof_pass2/holistic4/moder; T=$1 N=$2 SD=$3 G=$4 R=$5; shift 5; cd $D/sim
case $G in 3he) X="--capsule-pose -12.2,-35,-5.7,-0.082,0.097 --wrap-mm 2.0";; none) X="--slab Vac:1 --no-ls --july 10.25,4,-2";; b4c) X="--slab B4C:2.5 --slab-radius 30.25 --slab-pos -23,-28,1.3";; esac
export SCATLOG=$D/sim/$T.scatlog; /usr/bin/time -f "TIME %U s user %e wall %M kB" nice ~/.claude/jobs/22d6414e/tmp/moder/build/mx17_full_sim -t 1 -n $N -o ./$T -s $SD -g ArIso9010 --neutron $S/data/Final_evaluated_flux_Phase4_EAR2.root $S/data/ear2_profile_july2021_L19.3.root --beam-offset -2.2 -1.2 --gun-start-cm -79 \
 --emin .005 --emax 2 $X --al-cascade --ts --ts-h --score --room $M/$R --mechanics $M/mech_noplate.csv --drift-gaps 26.7,31.4,27.7,29.1 --gas-pressure-torr 720.8 "$@" > ../logs/$T.log 2>&1
grep -h "TIME\|Run Summary\|FATAL\|left out N" ../logs/$T.log | tr '\n' ' '; echo $T
