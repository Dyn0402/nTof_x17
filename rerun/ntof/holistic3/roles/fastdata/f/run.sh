#!/bin/bash
# run.sh TAG N SEED VTX "x,y,z" KIND(ion|gam) -- Geant4 11.4.3
source ~/Software/geant4-11.4.3/bin/geant4.sh; export ESCALE=1 SLABPOSE=$5 SLABFRAME=32.6,44,0.95
F=/media/ucla/work/ntof_pass2/holistic3/fastdata; S=$F/g4/MX17_Full_Geant; cd $F/f/sim; T=$1
if [ $6 = ion ]; then K="--ion 5:12"; else K="--gamma-lines 0.4776:1"; fi
nice timeout 5000 /tmp/fd_g4_1143/mx17_full_sim -t 1 -n $2 -o ./$T -s $3 -g ArIso9010 $K --pair-vertex-lib $F/f/sim/$4 --pair-vertex-vol Slab --slab B4C:2.4 --slab-radius 30.25 --no-ts --mechanics $S/data/geometry/ntof_mechanics_g4.csv --drift-gaps 26.7,31.4,27.7,29.1 --gas-pressure-torr 720.8 --compact > $T.log 2>&1
echo $2 > ${T}_n.txt; echo $T done $?
