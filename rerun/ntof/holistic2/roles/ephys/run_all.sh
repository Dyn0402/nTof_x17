# rebuilds everything (about 12 minutes, 2 processes). Channel table: ACC (eblock's table1_norm.csv in the format of acc_blocked.csv)
. /media/ucla/work/ntof_pass2/holistic2/ephys/env.sh; export ACC=$PWD/cache/acc_eblock.csv
$PY build.py 0 2 & $PY build.py 1 2 & wait
$PY ftree.py; $PY rate.py; $PY g4cap.py; $PY g4sel.py; $PY origin.py; $PY yield.py; $PY dca.py; $PY hard.py; $PY same.py; $PY gpair.py; bash two/run.sh; (cd two; $PY early2.py); $PY reach.py; $PY dx.py; $PY figrate.py
