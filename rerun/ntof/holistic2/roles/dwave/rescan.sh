. ./env.sh
while read r s t; do $PY scan3.py $r $s $t; done < scanlist.txt
