#!/bin/bash
# balance.sh: main cluster 4894902 to 180 jobs at once; as it drains, wrap cluster 4894903 up to 100; sum of both limits in the queue stays <= 285
timeout 60 ssh -o BatchMode=yes lxplus 'condor_qedit 4894902 JobMaterializeLimit 180 | tail -1'
for i in $(seq 60); do
  n=$(timeout 60 ssh -o BatchMode=yes lxplus "condor_q 4894902 -totals | grep query" | sed 's/.*query: \([0-9]*\) jobs.*/\1/'); [[ "$n" =~ ^[0-9]+$ ]] || { sleep 120; continue; }
  w=$((285-n)); [ $w -gt 100 ] && w=100; echo "$(date +%H:%M) main in queue $n -> wrap limit $w"
  [ $w -ge 17 ] && timeout 60 ssh -o BatchMode=yes lxplus "condor_qedit 4894903 JobMaterializeLimit $w | tail -1"; [ $w -ge 100 ] && exit 0; sleep 180
done
