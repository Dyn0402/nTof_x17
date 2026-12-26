#!/bin/bash
# waits for run_all.sh to finish rows B, C, D, adds the gain columns, and stops it before A3 (slow gas) and E (broken strips), which role `select` found unusable
cd "$(dirname "$0")"; L=${WORK_DATA:-/media/ucla/work}/nTof_x17/bench_xray/fit
for r in B C D; do until grep -qs r_mu $L/log/points_$r.log; do sleep 5; done; [ $r = D ] && pkill -f "bash run_all.sh" && sleep 1 && pkill -f "run_muons.py A3 5"; ../../../.venv/bin/python gainmap.py $r > $L/log/gain_$r.log 2>&1; done
