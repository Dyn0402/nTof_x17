cd /media/ucla/work/ntof_pass2/holistic2/ephys/two; . ../env.sh; cd two; for i in 0 1; do $PY sel.py $i 2 > sel$i.log 2>&1 & done; wait
for i in 0 1; do $PY walls.py $i 2 > walls$i.log 2>&1 & done; wait
$PY pairs.py > pairs.log 2>&1; echo done
