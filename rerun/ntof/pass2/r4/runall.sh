# build -> validation -> before/after.  Workers are children of this script: it stops with FAILED as soon as a step ends with an error, it never waits for a file.
cd /media/ucla/work/ntof_pass2/holistic2/tables; . ./env.sh; export PYTHONWARNINGS=ignore; unset X17_R4_OUT; date +%s > runall.start
two(){ n=$1; shift; "$@" 0 2 > $n.0.log 2>&1 & a=$!; "$@" 1 2 > $n.1.log 2>&1 & b=$!; wait $a; ra=$?; wait $b; rb=$?; if [ $ra -ne 0 ] || [ $rb -ne 0 ]; then echo "FAILED $n ($ra $rb) $(date)"; tail -3 $n.0.log $n.1.log; exit 1; fi; echo "ok $n $(date)"; }
two build $PY build.py; two flagval $PY flagval.py; $PY flagval.py sum || { echo FAILED sum; exit 1; }; two ba $PY ba.py; echo ALL DONE $(date)
