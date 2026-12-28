#!/bin/bash
# old run c1 (Geant4 11.3.2) repeated with 11.4.3: same points, disc 2.5 mm r 32 mm, frame 34,42,1.5
source ~/Software/geant4-11.4.3/bin/geant4.sh; F=/media/ucla/work/ntof_pass2/holistic3/fastdata; S=$F/g4/MX17_Full_Geant; cd $F/f/sim; export ESCALE=1 SLABPOSE=-25,-15,5 SLABFRAME=34,42,1.5; T=like
nice timeout 5000 /tmp/fd_g4_1143/mx17_full_sim -t 1 -n 200000 -o ./$T -s 61 -g ArIso9010 --ion 5:12 --pair-vertex-lib $F/sim/v_c_fast.csv --pair-vertex-vol Slab --slab B4C:2.5 --slab-radius 32 --no-ts --mechanics $S/data/geometry/ntof_mechanics_g4.csv --drift-gaps 26.7,31.4,27.7,29.1 --gas-pressure-torr 720.8 --compact > $T.log 2>&1
echo 200000 > ${T}_n.txt; echo $T done $?
