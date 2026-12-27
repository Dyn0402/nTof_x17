cd /media/ucla/work/ntof_pass2/holistic2/eblock; . ./env.sh; r=$1; s=$2; t=$3; shift 3; D=wf/${r}_${s}_$t
~/.venvs/xrd/bin/python fetch.py $r $s $t $D $* && $PY state2.py $D $r $s $t $*; rm -rf $D
