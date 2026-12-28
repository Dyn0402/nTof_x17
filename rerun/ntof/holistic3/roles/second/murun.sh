#!/bin/bash
# murun.sh <seed> -- 10,000 aimed muons -> tables; the ROOT file is deleted
cd /media/ucla/work/ntof_pass2/holistic3/second; . ~/Software/geant4/install/bin/geant4.sh; export LD_LIBRARY_PATH=$HOME/Software/root_6_40/lib:$LD_LIBRARY_PATH; G=/tmp/second_g4/src; . ./env.sh; T=/tmp/second_g4/run; mkdir -p $T mu; t=m_$1; [ -e mu/${t}_trk.parquet ] && exit 0
timeout 900 /tmp/second_g4/build/mx17_full_sim -t 1 -n ${2:-10000} -o $T/$t -s $((7000+10#$1)) -g ArIso9010 --cosmic --vertical-axis y --skim 0.2:1.5 --capsule-pose -15.2,-35,-8.1,-0.020,0.111 --mechanics $G/data/geometry/ntof_mechanics_g4.csv --drift-gaps 26.7,31.4,27.7,29.1 --gas-pressure-torr 720.8 --pixe k > $T/$t.log 2>&1
timeout 600 $PY mured.py $T/${t}_t0.root mu/$t && rm -f $T/${t}_t0.root $T/${t}_skim.csv
