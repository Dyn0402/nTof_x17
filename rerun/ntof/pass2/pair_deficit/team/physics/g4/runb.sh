#!/usr/bin/env bash
# run.sh <tag> <n> <seed> <lines>  : local Geant4 11.4.3, one gamma per event from the library's Al capture points
source ~/Software/geant4-11.4.3/bin/geant4.sh; R=~/CLionProjects/MX17_Full_Geant; B=/tmp/phys_g4/build
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$(grep ROOT_DIR $R/build-r6404-g4114/CMakeCache.txt | head -1 | cut -d= -f2 | sed 's#/cmake##'):~/Software/geant4-11.4.3/lib
export BETA_Q=${BETA_Q:-13.369}
cd "$(dirname "$0")"; nice $B/mx17_full_sim -t 1 -n $2 -o ./$1 -s $3 -g ArIso --gamma-lines "$4" --pair-vertex-lib cfrplib.csv --pair-vertex-vol He3Cap_CFRP > $1.log 2>&1
