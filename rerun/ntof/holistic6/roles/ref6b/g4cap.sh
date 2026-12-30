#!/bin/bash
# g4cap.sh tag points seed n: cascades at the points (as captrk/cap.sh), output here
. ~/.claude/jobs/22d6414e/tmp/captrk/geo.sh; cd ~/.claude/jobs/22d6414e/tmp/ref6b/run; export SECOND_KILL_BD=1; O=/media/ucla/work/ntof_pass2/holistic6/ref6b/sim
nice timeout 7200 $B/build/mx17_full_sim -t 1 -n $4 -o ./$1 -s $3 $GEO $CAP --gamma-lines al --pair-vertex-lib $2 --pair-vertex-vol "" --pixe k --skim 0.2:1.5 > $1.log 2>&1 && /home/dylan/PycharmProjects/nTof_x17/.venv/bin/python /media/ucla/work/ntof_pass2/holistic2/geant/reduce_ev_v3.py $1_t0.root $O/$1 && cp $1_skim.csv $O/ && rm -f $1_t0.root; tail -1 $1_skim.csv
