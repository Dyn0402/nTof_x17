#!/bin/bash
# build.sh -- private build of MX17_Geant (185acf7, copied with git archive to $WORK_DATA/nTof_x17/bench_xray/geant/src) with the bench X-ray add-on
S=$(cd $(dirname $0); pwd); W=${WORK_DATA:-/media/ucla/work}/nTof_x17/bench_xray/geant; B=${XR_BUILD:-$HOME/.cache/bench_xray_build}
cp $S/g4mod/XrayScorer.hh $W/src/include/; python3 $S/g4mod/patch.py $W/src || exit 1
source ~/Software/geant4/install/bin/geant4.sh; mkdir -p $B; cd $B; cmake $W/src -DCMAKE_BUILD_TYPE=Release -DCMAKE_DISABLE_FIND_PACKAGE_ROOT=ON > cmake.log && make -j5 2>&1 | grep -E "error|warning: unused|Built|\*\*\*" 
