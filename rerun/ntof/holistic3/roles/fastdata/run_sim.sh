#!/bin/bash
# run_sim.sh TAG N SEED VTX "x,y,z" "rin,rout,t" -- 12B decays at the points of sim/VTX around the B4C disc (private Geant4 build, /tmp/fastdata_build) -> sim/TAG_light.f32
source ~/Software/geant4/install/bin/geant4.sh; export LD_LIBRARY_PATH=$HOME/Software/root_6_40/lib:$LD_LIBRARY_PATH ESCALE=1 SLABPOSE=$5 SLABFRAME=$6
F=/media/ucla/work/ntof_pass2/holistic3/fastdata; S=$F/g4/MX17_Full_Geant; cd $F/sim; T=$1
nice timeout 3000 /tmp/fastdata_build/mx17_full_sim -t 1 -n $2 -o ./$T -s $3 -g ArIso9010 --ion 5:12 --pair-vertex-lib $F/sim/$4 --pair-vertex-vol Slab --slab B4C:2.5 --slab-radius 32 --no-ts --mechanics $S/data/geometry/ntof_mechanics_g4.csv --drift-gaps 26.7,31.4,27.7,29.1 --gas-pressure-torr 720.8 --compact > $T.log 2>&1
echo $2 > ${T}_n.txt; rm -f ${T}_t0.root ${T}_t-*.root ${T}.root; echo $T done
