#!/bin/bash
# run.sh <class> <seed> <n> : 12B ions at rest, births even in height; same geometry and options as cross/run.sh
P=~/.claude/jobs/22d6414e/tmp/cross; W=/media/ucla/work/ntof_pass2; H=$W/holistic5/ref5c; T=~/.claude/jobs/22d6414e/tmp/ref5c; mkdir -p $T; t=ion_$1_$2
. ~/Software/geant4-11.4.3/bin/geant4.sh; export LD_LIBRARY_PATH=$HOME/Software/root_6_40/lib:$LD_LIBRARY_PATH OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 XS_PROFILE=$W/holistic3/xs/new/profile_B2.txt PAIRS_SKIM2=.08; cd $T
/usr/bin/time -f "TIME %U s %M kB" timeout 7000 nice $P/build/mx17_full_sim -t 1 -n $3 -o ./$t -s $2 -g ArIso9010 --ion 5:12 --pair-vertex-lib $H/flat_$1.csv --pair-vertex-vol "" --capsule-pose -14.78,-35,-9.51,-0.0489,0.1594 --pub-capsule --mechanics $P/mech_nosheet.csv --drift-gaps 26.7,31.4,27.7,29.1 --gas-pressure-torr 720.8 --skim 0.2:1.5 > $t.log 2>&1 || { echo $t FAILED; exit 1; }
~/PycharmProjects/nTof_x17/.venv/bin/python $W/holistic4/pairs2/reduce_ev.py ${t}_t0.root $H/sim/$t --block=200000 > $t.red 2>&1 && rm -f ${t}_t0.root && echo $3 > $H/sim/${t}_n.txt; echo $t $(grep TIME $t.log) $(tail -1 $t.red)
