#!/bin/bash
# gam.sh <tag> <n> <seed> <3he|none|b4c> <room file> <volume prefixes>: 56Fe(n,g) cascades (hard's casfe.sh list) from the volumes, in the full room, scorer output -> sim/<tag>_clu.root
source ~/Software/geant4-11.4.3/bin/geant4.sh; export LD_LIBRARY_PATH=$HOME/Software/root_6_40/lib:$LD_LIBRARY_PATH
M=/media/ucla/work/ntof_pass2/holistic3/room/model; D=/media/ucla/work/ntof_pass2/holistic4/metal; T=$1 N=$2 SD=$3 G=$4 R=$5 V=$6; cd $D/sim
L="7.631:28,7.646:24,7.279+0.352:5.5,6.019+1.613:9,5.920+1.725:9,6.381+1.260:0.8,4.810+2.830:1.6,4.218+3.430:4,4.4+2.1+1.1:10,3.4+2.6+1.6:8"
case $G in 3he) X="--capsule-pose -12.2,-35,-5.7,-0.082,0.097 --wrap-mm 2.0";; none) X="--slab Vac:1 --no-ls --july 10.25,4,-2";; b4c) X="--slab B4C:2.5 --slab-radius 30.25 --slab-pos -23,-28,1.3";; esac
/usr/bin/time -f "TIME %U s user %e wall %M kB" nice ~/.claude/jobs/22d6414e/tmp/metal/s/b2/mx17_full_sim -t 1 -n $N -o ./$T -s $SD -g ArIso9010 --gamma-lines $L --vol-source $V $X --score --room $R --mechanics $M/mech_noplate.csv --drift-gaps 26.7,31.4,27.7,29.1 --gas-pressure-torr 720.8 > ../logs/$T.log 2>&1
grep -h "TIME\|Run Summary\|VOLSOURCE\|FATAL" ../logs/$T.log | tr '\n' ' '; echo $T
