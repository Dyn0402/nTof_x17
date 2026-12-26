. ./env.sh; export PYTHONWARNINGS=ignore
while pgrep -f "feat.py 0 1" >/dev/null || pgrep -f "mk_late.py" >/dev/null; do sleep 2; done
echo feat files $(ls cache/feat | wc -l)
$PY - <<'P'
import glob,os,pyarrow.parquet as pq
n=0
for f in glob.glob('cache/late/*.parquet'):
    if 'x_f' not in pq.read_schema(f).names: os.remove(f); n+=1
print('late files made before their features, redone:',n)
P
$PY mk_late.py 0 2 & $PY mk_late.py 1 2 & wait; echo late files $(ls cache/late | wc -l)
$PY gain.py > gain.log 2>&1 & $PY arr0.py > arr0.log 2>&1 & wait; echo finished
