. ./env.sh; export PYTHONWARNINGS=ignore; while [ $(ls stage3_r4/*stat*.meta.json | wc -l) -lt 293 ]; do sleep 5; done; echo production complete $(date); while pgrep -f "build.py" > /dev/null; do sleep 5; done; echo all complete $(date)
for i in 0 1; do $PY flagval.py $i 2 & done; wait; $PY flagval.py sum; for i in 0 1; do $PY ba.py $i 2 & done; wait; echo finished $(date)
