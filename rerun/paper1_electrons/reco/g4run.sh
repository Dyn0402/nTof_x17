#!/bin/bash
# g4run.sh -- all Geant4 points: current chamber header, bench gas ArIso 95/5, gun 4 mm in front of the window dome
source /home/dylan/Software/geant4-11.4.3/bin/geant4.sh
W=/media/ucla/work/claude-jobs/08e670c7/electrons_reco; B=~/.cache/er_build; PY=/home/dylan/PycharmProjects/nTof_x17/.venv/bin/python
one(){ p=$1; E=$2; th=$3; n=$4; s=$5; t=${p}_${E}_${th}; T=$W/steps/raw_$t
  if [ $p = muon ]; then $PY - $th $n $T.tab <<'P'
import sys,numpy as np
th,n,o=float(sys.argv[1]),int(sys.argv[2]),sys.argv[3]; r=np.random.default_rng(7); a=np.tan(np.radians(th))
u=a+r.uniform(-.0262,.0262,(n,2))
with open(o,'w') as f:
    for i,(x,y) in enumerate(u): c=1/np.sqrt(1+x*x+y*y); f.write(f'{i},muon,4000,{x*c:.8f},{y*c:.8f},{c:.8f},0,0\n')
P
  X="--primaries-table $T.tab"; fi
  cd $B; PATH_TRUTH=$T.path ./mm_sim -m sr90 -g ArIso -p $p -e $E -n $n -t 1 -s $s --theta-x $th --theta-y $th $X -o $T > $T.log 2>&1
  $PY $W/src/select_steps.py $T $th $W/steps/$t && rm -f $T.tab ${T}_t0_clusters.csv ${T}_t0_events.csv $T.path; }
export -f one; export W B PY
s=100; for th in 0 12; do for c in "muon 4000 1600" "electron 3 38000" "electron 4 25000" "electron 6 14000" "electron 8 9000" "electron 12 5000" "electron 16 4000"; do set -- $c; s=$((s+1)); echo $1 $2 $th $3 $s; done; done | xargs -P 11 -L1 bash -c 'one $0 $1 $2 $3 $4'
