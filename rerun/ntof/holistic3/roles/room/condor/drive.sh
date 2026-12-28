#!/bin/bash
# drive.sh: keeps the jobs in the queue (idle + running) of all ROOM1227 clusters <= 290. Order: wrap, july, then main. Submits july.sub when there is room for it.
Q(){ timeout 60 ssh -o BatchMode=yes lxplus "condor_q $1 -totals 2>/dev/null | grep 'Total for query'" | sed 's/.*query: \([0-9]*\) jobs.*/\1/'; }
L(){ timeout 60 ssh -o BatchMode=yes lxplus "condor_qedit $1 JobMaterializeLimit $2 | tail -1"; }
M=4894902; W=4894903; H=4894868; Y=""; L $M 120
for i in $(seq 160); do
  m=$(Q $M); w=$(Q $W); h=$(Q $H); y=0; [ -n "$Y" ] && y=$(Q $Y); [[ "$m$w$h$y" =~ ^[0-9]+$ ]] && [ -n "$m" ] && [ -n "$w" ] && [ -n "$h" ] || { sleep 120; continue; }
  f=$((290-m-w-h-y)); echo "$(date +%H:%M) main $m wrap $w halo $h july $y free $f"
  if [ $f -gt 0 ]; then n=$((w+f)); [ $n -gt 100 ] && n=100; [ $n -gt $w ] && [ $w -gt 0 ] && L $W $n; f=$((f-(n-w))); [ $w -eq 0 ] && f=$((290-m-h-y))
    if [ -z "$Y" ] && [ $f -ge 60 ]; then o=$(timeout 90 ssh -o BatchMode=yes lxplus 'cd ~/condor/ntof/ROOM1227 && condor_submit july.sub' 2>&1); echo "$o"; Y=$(echo "$o" | grep -o "cluster [0-9]*" | head -1 | cut -d' ' -f2); fi; fi
  if [ -n "$Y" ] && [ $w -eq 0 ]; then g=$((290-h-y)); [ $g -gt 280 ] && g=280; [ $g -gt 0 ] && L $M $g; fi
  [ -n "$Y" ] && [ $((m+w+h+y)) -eq 0 ] && { echo ALLDONE; exit 0; }
  timeout 60 ssh -o BatchMode=yes lxplus "condor_q $M $W $H $Y -hold -af HoldReason 2>/dev/null | head -2" | grep . && { echo HELD; exit 2; }
  sleep 180
done; echo TIMEOUT; exit 4
