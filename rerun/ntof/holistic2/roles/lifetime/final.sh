#!/bin/bash
# final.sh -- everything after step.sh, in order
cd /media/ucla/work/ntof_pass2/holistic2/lifetime; export OMP_NUM_THREADS=1; P=/home/dylan/PycharmProjects/nTof_x17/.venv/bin/python
for s in slow2 kernel slow3 slow4 const lp "sysfinal 20" "splits2 20" "splits2 28" perrun recipes gaindrift spec2 dream "toys2 200 20" fig_b12 fig_other fig_spec fig_summary; do set -- $s; echo "== $s"; $P $1.py $2 $3 > log_$1${3:+_t}.txt 2>&1 || echo FAILED $s; [ "$1" = splits2 ] && cp log_splits2.txt log_splits2_$2.txt; done; echo finaldone
