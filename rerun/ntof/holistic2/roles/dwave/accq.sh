. ./env.sh
while [ $(pgrep -fc "ntof_reco.py --run") -ge 2 ]; do sleep 5; done
nice $PY acc_b1.py > acc.log 2>&1; nice $PY acc_b1AC.py A >> acc.log 2>&1; nice $PY acc_b1AC.py C >> acc.log 2>&1; $PY acc_table.py >> acc.log 2>&1; echo DONE >> acc.log
