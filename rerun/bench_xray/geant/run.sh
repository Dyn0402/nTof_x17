#!/bin/bash
# run.sh <name> <n> <seed> <bias B, 0 = none> [threads] ; environment XR_G4PIXE=1 (Geant4's own PIXE), XR_NOPAI=1, XR_GAP (default 28.3 mm), TAB (primaries table)
W=${WORK_DATA:-/media/ucla/work}/nTof_x17/bench_xray/geant; source ~/Software/geant4/install/bin/geant4.sh; export XR_OUT=$W/out/$1 XR_BIAS=$4 XR_GAP=${XR_GAP:-28.3}; D=$(mktemp -d); cd $D
/usr/bin/time -f "%e s wall %U s cpu %M kB" nice ${XR_BUILD:-$HOME/.cache/bench_xray_build}/mm_sim -g ArIso --primaries-table ${TAB:-$W/muons.csv} -n $2 -s $3 -t ${5:-5} -o x > $W/out/$1.log 2>&1; echo $2 > $W/out/$1.n; tail -1 $W/out/$1.log; rm -r $D
