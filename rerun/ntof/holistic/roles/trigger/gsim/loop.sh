#!/bin/bash
# loop.sh PART: gamma sources, 500k events a file
cd /media/ucla/work/ntof_pass2/holistic/trigger; PY=/home/dylan/PycharmProjects/nTof_x17/.venv/bin/python
for i in 1 2 3 4; do
 [ $1 = 0 ] && L="far:5200:dump axis:600:axup axis:-600:axdn" || L="axis:0:axis far:-1040:plug"
 for q in $L; do IFS=: read m y n <<< "$q"; T=${n}_$i; [ -f gsim/$T.json ] && continue; bash gsim/run.sh $m $y $T 500000 $((RANDOM+i)) 7.6; $PY gred.py $T && rm -f gsim/${T}_t0.root; done; done
echo LOOPDONE
