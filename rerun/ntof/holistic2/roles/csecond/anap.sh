#!/bin/bash
# like ana.sh, but pauses whatever bench2 workers are running now and wakes only those
pids=$(ps -eo pid,stat,args | awk '/bench2.py/ && !/awk/ && $2 !~ /^T/ {print $1}'); [ -n "$pids" ] && kill -STOP $pids 2>/dev/null
trap '[ -n "$pids" ] && kill -CONT $pids 2>/dev/null' EXIT
cd /media/ucla/work/ntof_pass2/holistic2/csecond; . ./env.sh; $PY "$@"
