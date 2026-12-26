#!/bin/bash
# heed.sh -- Garfield/Heed cross-check: bare 28.3 mm slab of Ar/iC4H10 95/5 at 11 deg, eight muon energies (octile centres of muons.csv), one process
export ROOTSYS=$HOME/Software/root_6_40 GARFIELD_INSTALL=$HOME/Software/garfield/install-r6404-g4114; export HEED_DATABASE=$GARFIELD_INSTALL/share/Heed/database LD_LIBRARY_PATH=$ROOTSYS/lib:$GARFIELD_INSTALL/lib:$HOME/Software/geant4-11.4.3/lib; W=${WORK_DATA:-/media/ucla/work}/nTof_x17/bench_xray/geant; k=0
for E in $(cut -d, -f3 $W/muons.csv | sort -g | awk '{a[NR]=$1} END{for(i=0;i<8;i++) print a[int((i+.5)*NR/8)]*1e6}'); do nice ~/.cache/bench_xray_heed/heed_mip ArIso 28.3 11 ${1:-3000} $W/heed/mu$k mu- $E $((k+1)); k=$((k+1)); done
