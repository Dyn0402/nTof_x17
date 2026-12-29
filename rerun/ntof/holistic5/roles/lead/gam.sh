#!/bin/bash
# gam.sh TAG N SEED LIB.csv LINES ROOM [extra]: photons born at the points of LIB (capture places in lead), set-up of 9-10 July without target -> sim/TAG_clu.root
source ~/Software/geant4-11.4.3/bin/geant4.sh; export LD_LIBRARY_PATH=$HOME/Software/root_6_40/lib:$LD_LIBRARY_PATH; unset LEADLOG
M=/media/ucla/work/ntof_pass2/holistic3/room/model; D=/media/ucla/work/ntof_pass2/holistic5/lead; T=$1 N=$2 SD=$3 L=$4 G=$5 R=$6; shift 6; cd $D/sim
/usr/bin/time -f "TIME %U s user %e wall %M kB" nice timeout 7200 ~/.claude/jobs/22d6414e/tmp/lead/build/mx17_full_sim -t 1 -n $N -o ./$T -s $SD -g ArIso9010 --gamma-lines $G --pair-vertex-lib $L --pair-vertex-vol pt --slab Vac:1 --no-ls --july 10.25,4,-2 --score --room $M/$R --mechanics $M/mech_noplate.csv --drift-gaps 26.7,31.4,27.7,29.1 --gas-pressure-torr 720.8 "$@" > ../logs/$T.log 2>&1
grep -h "TIME\|Run Summary\|FATAL" ../logs/$T.log | tr '\n' ' '; echo $T
