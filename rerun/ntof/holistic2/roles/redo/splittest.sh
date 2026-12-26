export ANA_=/media/dylan/data/x17/holistic2/redo/ana_r4g; . /media/ucla/work/ntof_pass2/holistic2/redo/env.sh; export CODE=$BIG/code2 PYTHONPATH=$BIG/code2; cd $CODE
for s in 0 1; do SPLIT=$s SUB=t$s/ $PY $R/sc12.py A late run_145 > $R/log/t$s.log 2>&1; done; echo done
