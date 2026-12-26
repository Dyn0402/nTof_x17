. ./env.sh; for k in $(tail -n +2 pick.csv | cut -d, -f1); do [ -f res1/$k.json ] || $PY flags.py $k > res1/$k.log 2>&1 || echo FAIL $k; done; echo done
