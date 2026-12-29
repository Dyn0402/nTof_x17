#!/bin/bash
# g4l.sh TAG N SEED EMIN EMAX TARGET ROOM [extra]: beam before collimator 2 (S1_ap.npy, plane L = 15.05 m, y = -463.5 cm) through collimator, floor, pile, room; neutron track length in every lead part (LEADLOG)
source ~/Software/geant4-11.4.3/bin/geant4.sh; export LD_LIBRARY_PATH=$HOME/Software/root_6_40/lib:$LD_LIBRARY_PATH
S=~/CLionProjects/MX17_Full_Geant_room; M=/media/ucla/work/ntof_pass2/holistic3/room/model; D=/media/ucla/work/ntof_pass2/holistic5/lead; T=$1 N=$2 SD=$3 A=$4 B=$5 G=$6 R=$7; shift 7; cd $D/sim
case $G in 3he) X="--capsule-pose -12.2,-35,-5.7,-0.082,0.097 --wrap-mm 2.0";; none) X="--slab Vac:1 --no-ls --july 10.25,4,-2";; esac
export LEADLOG=$D/sim/$T; /usr/bin/time -f "TIME %U s user %e wall %M kB" nice timeout 7200 ~/.claude/jobs/22d6414e/tmp/lead/build/mx17_full_sim -t 1 -n $N -o ./$T -s $SD -g ArIso9010 --neutron $S/data/Final_evaluated_flux_Phase4_EAR2.root $S/data/ear2_profile_july2021_L19.3.root \
 --halo /media/ucla/work/ntof_pass2/holistic3/beamsim/source/S1_ap.npy --gun-start-cm -463.5 --beam-offset 0 0 --emin $A --emax $B $X --al-cascade --ts --ts-h --score --room $M/$R --mechanics $M/mech_noplate.csv --drift-gaps 26.7,31.4,27.7,29.1 --gas-pressure-torr 720.8 "$@" > ../logs/$T.log 2>&1
grep -h "HALO\|TIME\|Run Summary\|FATAL\|left out N" ../logs/$T.log | tr '\n' ' '; echo $T
