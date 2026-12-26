#!/usr/bin/env bash
# lane7.sh -- after lane6: rates per trigger (with the referee's pass1_tracks on main), wall/plastic of B with the two exports, the tracks the old gate of det_a_intra let through
. /media/ucla/work/ntof_pass2/holistic2/redo/env.sh; cd $R; while pgrep -f "lane6.sh" >/dev/null; do sleep 5; done
export PYTHONPATH=/home/dylan/PycharmProjects/nTof_x17
for s in gate2 bexport rates; do nice $PY $s.py > log/$s.log 2>&1 || echo FAIL $s; done > log/lane7.log
echo done >> log/lane7.log
