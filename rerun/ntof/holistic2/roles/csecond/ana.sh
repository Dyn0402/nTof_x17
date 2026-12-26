#!/bin/bash
# run an analysis step while queue 2 is paused, to stay within two processes
pids=$(pgrep -f "csecond_q2|bench2.py A"); [ -n "$pids" ] && kill -STOP $pids 2>/dev/null
cd /media/ucla/work/ntof_pass2/holistic2/csecond; . ./env.sh; $PY "$@"; r=$?
[ -n "$pids" ] && kill -CONT $pids 2>/dev/null; exit $r
