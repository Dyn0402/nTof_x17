#!/bin/bash
# g4pts.sh tag seed offx offz: beam-only run (as captrk's cq), capture points in the capsule
. ~/.claude/jobs/22d6414e/tmp/captrk/geo.sh; cd ~/.claude/jobs/22d6414e/tmp/ref6b/run; export SECOND_KILL_BD=1
NEU="--neutron $D/Final_evaluated_flux_Phase4_EAR2.root $D/ear2_profile_july2021_L19.3.root --beam-offset $3 $4 --al-cascade --ts --bias-capsule 20"
nice timeout 3000 $B/build/mx17_full_sim -t 1 -n 1600000 -o ./$1 -s $2 $GEO $CAP $NEU --emin 0.001 --emax 0.05 > $1.log 2>&1; echo rc $?; ls -la $1*
