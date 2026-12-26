#!/usr/bin/env bash
# lane.sh <log> <steps...>  run DOWNSTREAM steps one after the other
l=$1; shift; cd /media/ucla/work/ntof_pass2/holistic2/redo
for s in "$@"; do /usr/bin/time -f "TIME $s %es %MkB" bash down.sh $s || echo "FAIL $s"; done > log/$l.log 2>&1
