#!/bin/bash
# fill.sh: keeps nplate (4895118) + b4n (4895631) <= 295 jobs in the queue: raises the limit of b4n when nplate drains. Ends when both are empty or a job is held.
S(){ timeout 60 ssh -o BatchMode=yes lxplus "$1"; }
for i in $(seq 200); do
  o=$(S 'a=$(condor_q 4895118 -af ProcId 2>/dev/null | wc -l); b=$(condor_q 4895631 -af ProcId 2>/dev/null | wc -l); h=$(condor_q 4895118 4895631 -hold -af HoldReason 2>/dev/null | wc -l); echo $a $b $h $(grep -c "return value 0" ~/condor/ntof/ROOM1227/nplate/logs/nplate.log) $(grep -c "return value 0" ~/condor/ntof/ROOM1227/b4n/logs/b4n.log)')
  read a b h d1 d2 <<< "$o"; [ -z "$d2" ] && { sleep 120; continue; }
  echo "$(date +%H:%M) nplate $a b4n $b held $h done $d1 $d2"
  [ "$h" -gt 0 ] && { echo HELD; exit 2; }
  [ "$d1" -ge 587 ] && [ "$d2" -ge 421 ] && { echo ALLDONE; exit 0; }
  l=$((295-a)); [ $l -lt 10 ] && l=10; [ $l -gt 290 ] && l=290
  [ "$b" -gt 0 ] && [ "$l" != "$last" ] && { S "condor_qedit 4895631 JobMaterializeLimit $l" | tail -1; last=$l; }
  sleep 280
done; echo TIMEOUT
