#!/usr/bin/env bash
# run_both.sh -- the pass-2 downstream, then the pass-1 baseline on the same code (BASELINE_PASS1.sh).  The pair-vertex
# figures in the repo are written by both: the pass-2 set is kept aside and put back at the end.
set -uo pipefail
cd "$(dirname "$0")/../../.."
L=${WORK_DATA:-/media/ucla/work}/ntof_pass2/logs; F=ntof_athens_26/pair_vertex_imaging/figures; K=${WORK_DATA:-/media/ucla/work}/ntof_pass2/ana/repo_figures
mv /media/ucla/work/ntof_pass2/ana /media/ucla/work/ntof_pass2/ana_w30 2>/dev/null
JOBS=8 nice bash rerun/ntof/pass2/DOWNSTREAM.sh > $L/downstream3.log 2>&1 || { echo "pass-2 downstream FAILED"; tail -5 $L/downstream3.log; exit 1; }
echo "pass-2 downstream done $(date +%T)"; rm -rf $K; mkdir -p $K; cp -r $F/. $K/
JOBS=8 nice bash rerun/ntof/pass2/BASELINE_PASS1.sh > $L/baseline.log 2>&1; rc=$?
cp -r $K/. $F/; echo "baseline exit $rc $(date +%T)"; tail -3 $L/baseline.log
