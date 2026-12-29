#!/bin/bash
# cos.sh <tag> <n> <seed> <cos power> -- beam-off cosmic muons on the July set-up without the rear sheet (Geant4 11.4.3, disc of 650 mm normal to the muon) -> response/sim/<tag>_arms.parquet
T=~/.claude/jobs/22d6414e/tmp/response; . ~/Software/geant4-11.4.3/bin/geant4.sh; export LD_LIBRARY_PATH=$HOME/Software/root_6_40/lib:$LD_LIBRARY_PATH; O=/media/ucla/work/ntof_pass2/holistic4/response/sim; mkdir -p $O; cd $T/run
export COSMIC_DISC=650 COSMIC_N=$4
/usr/bin/time -f "TIME %U s %M kB" nice timeout 7200 $T/build/mx17_full_sim -t 1 -n $2 -o ./$1 -s $3 -g ArIso9010 --cosmic --capsule-pose -15.2,-35,-8.1,-0.020,0.111 --mechanics $T/mech_nosheet.csv --drift-gaps 26.7,31.4,27.7,29.1 --gas-pressure-torr 720.8 $5 $6 > $1.log 2>&1
tail -4 $1.log; ls -la $1*; nice timeout 1500 /home/dylan/PycharmProjects/nTof_x17/.venv/bin/python /media/ucla/work/ntof_pass2/holistic4/response/redcos.py $1_t0.root $O/$1 && echo $2 > $O/$1_n.txt && rm -f $1_t0.root; cp $1.log $O/
