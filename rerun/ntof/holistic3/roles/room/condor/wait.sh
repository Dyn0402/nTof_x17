#!/bin/bash
# wait.sh <cluster list> <hours>: returns when no job of the clusters is left in the queue, when one is held, or after <hours>
for i in $(seq $(( $2 * 20 ))); do
  s=$(timeout 60 ssh -o BatchMode=yes lxplus "condor_q $1 -totals | grep 'Total for query'" 2>&1); echo "$(date +%H:%M) $s"
  echo "$s" | grep -q "query: 0 jobs" && exit 0; echo "$s" | grep -q "[1-9][0-9]* held" && { echo HELD; exit 2; }; echo "$s" | grep -qi "2FA\|password" && { echo LOGIN; exit 3; }; sleep 180
done; echo TIMEOUT; exit 4
