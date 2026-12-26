#!/usr/bin/env bash
# down.sh <steps...>  the DOWNSTREAM steps on the r4 view, private code copy, outputs in $BIG/ana_r4 (VIEW_/LABEL_/ANA_ select another view)
. /media/ucla/work/ntof_pass2/holistic2/redo/env.sh
cd $CODE && JOBS=${JOBS:-1} nice bash rerun/ntof/PASS1_DOWNSTREAM.sh "$@"
