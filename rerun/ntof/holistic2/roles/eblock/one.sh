cd /media/ucla/work/ntof_pass2/holistic2/eblock; . ./env.sh; D=wf/$1_$2_$3
[ -f state/$1_$2_$3_2.npz ] && exit 0
~/.venvs/xrd/bin/python fetch.py $1 $2 $3 $D 3 4 7 8 1 2 && $PY state.py $D $1 $2 $3; rm -rf wf/$1_$2_$3
