. ./env.sh
J=""
for t in 000 001 002 003 004 005 006; do echo run_145 stat090_0000 260805_14H06_$t; done > scanlist.txt
ls /media/ucla/work/claude-jobs/bcad1a92/wf/run_145/stat090_0001/decoded_root | grep _01.root | sed 's/.*datrun_/run_145 stat090_0001 /;s/_01.root//' >> scanlist.txt
ls /media/ucla/work/claude-jobs/bcad1a92/wf/run_104/stat090_0003/decoded_root | grep _01.root | sed 's/.*datrun_/run_104 stat090_0003 /;s/_01.root//' | head -7 >> scanlist.txt
while read r s t; do [ -f scan_${r}_${s}_${t}_y.npz ] || echo $r $s $t; done < scanlist.txt | xargs -P2 -L1 $PY scan.py
