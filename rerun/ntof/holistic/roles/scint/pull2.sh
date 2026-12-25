cd /media/ucla/work/ntof_pass2/holistic/scint
while read r s; do [ $r = run_145 ] || /home/dylan/PycharmProjects/nTof_x17/.venv/bin/python pull.py $r $s 70 </dev/null >> pull.log 2>&1; done < jobs2.txt
