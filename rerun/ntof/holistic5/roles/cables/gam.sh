#!/bin/bash
# gam.sh <tag> <n> <seed> <3he|none|b4c> <volume prefixes> [Cl|Cu]: capture cascades from the volumes in the full room (metal's binary, Geant4 11.4.3) -> sim/<tag>_clu.root
source ~/Software/geant4-11.4.3/bin/geant4.sh; export LD_LIBRARY_PATH=$HOME/Software/root_6_40/lib:$LD_LIBRARY_PATH
M=/media/ucla/work/ntof_pass2/holistic3/room/model; D=/media/ucla/work/ntof_pass2/holistic5/cables; T=$1 N=$2 SD=$3 G=$4 V=$5 EL=${6:-Cl}; cd $D/sim
Cl="7.790+0.788:8,7.414+1.165:10,6.978+1.601:2.2,6.628+1.951:4.5,6.620+1.959:5,6.620+0.794+1.165:2.7,6.111+0.517+1.951:13,6.111+0.517+0.786+1.165:7,5.903+2.676:1.1,5.715+2.864:5.3,5.517+1.898+1.165:1.7,4.980+3.600:2.5,4.980+2.435+1.165:2.5,4.440+2.970+1.165:3,2.9+2.8+1.7+1.165:15,3.4+3.2+1.95:15"
Fe="7.631:28,7.646:24,7.279+0.352:5.5,6.019+1.613:9,5.920+1.725:9,6.381+1.260:0.8,4.810+2.830:1.6,4.218+3.430:4,4.4+2.1+1.1:10,3.4+2.6+1.6:8"
case $G in 3he) R=$D/../../holistic4/metal/model/S1_3He.txt; X="--capsule-pose -12.2,-35,-5.7,-0.082,0.097 --wrap-mm 2.0";; none) R=$D/../../holistic4/metal/model/S1_none.txt; X="--slab Vac:1 --no-ls --july 10.25,4,-2";; b4c) R=$D/../../holistic4/metal/model/S1_B4C.txt; X="--slab B4C:2.5 --slab-radius 30.25 --slab-pos -23,-28,1.3";; esac
/usr/bin/time -f "TIME %U s user %e wall %M kB" nice ~/.claude/jobs/22d6414e/tmp/metal/s/b2/mx17_full_sim -t 1 -n $N -o ./$T -s $SD -g ArIso9010 --gamma-lines ${!EL} --vol-source $V $X --score --room $R --mechanics $M/mech_noplate.csv --drift-gaps 26.7,31.4,27.7,29.1 --gas-pressure-torr 720.8 > ../logs/$T.log 2>&1
grep -h "TIME\|Run Summary\|VOLSOURCE\|FATAL\|Exception" ../logs/$T.log | tr '\n' ' ' | cut -c1-500; echo $T
