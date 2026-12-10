#!/bin/bash
# Feed the remaining D pass-2 jobs into condor, longest first, as room appears under our 1,000-core cap.
# Dylan 2026-12-10: D should finish by Wednesday 12-16; longest jobs first (pass-1 wall time, sort_d.py).
# Cluster 4824386 was paused at proc 763 (condor_qedit JobMaterializePaused 1); its 60 running jobs finish
# on their own.  jobs_D_rest_sorted.txt = lines 764-3937 of jobs_tomorrow_0.txt, longest first.
# Runs from acrontab every 10 min.  Each run: room = 1000 - (our running + idle cores, condor_budget status);
# submit the next min(room/4, 100) jobs as one cluster (own log dir log_Dsort_NNN, through the ~/bin shim).
# Stop it: touch feed_d.stop.  State: feed_d.next (lines already submitted), feed_d.log.
D=$HOME/x17rerun/ntof/pass2_2026-12-01
cd "$D" || exit 1
export PATH=$HOME/bin:$PATH
LIST=jobs_D_rest_sorted.txt; PTR=feed_d.next; CAP=1000; CPJ=4; MAXCHUNK=100; MINCHUNK=8
log() { echo "$(date '+%F %T') $*" >> feed_d.log; }
[ -f feed_d.stop ] && exit 0
if ! mkdir feed_d.lock 2>/dev/null; then
  # a lock older than 30 min is left by a killed run
  [ -n "$(find feed_d.lock -maxdepth 0 -mmin +30 2>/dev/null)" ] && rmdir feed_d.lock && log "stale lock removed"
  exit 0
fi
trap 'rmdir "$D/feed_d.lock"' EXIT
date "+%F %T" > feed_d.heartbeat
next=$(cat $PTR 2>/dev/null || echo 0); total=$(grep -c . $LIST)
if [ "$next" -ge "$total" ]; then
  [ -f feed_d.done ] || { log "all $total jobs submitted"; touch feed_d.done; }
  exit 0
fi
st=$(condor_budget status 2>/dev/null | grep -m1 'our cores now')
run=$(echo "$st" | sed -n 's/.*now: \([0-9]*\) running, \([0-9]*\) idle.*/\1/p')
idl=$(echo "$st" | sed -n 's/.*now: \([0-9]*\) running, \([0-9]*\) idle.*/\2/p')
if [ -z "$run" ] || [ -z "$idl" ]; then log "no answer from condor_budget status: '$st'"; exit 0; fi
room=$((CAP - run - idl)); n=$((room / CPJ))
[ $n -gt $MAXCHUNK ] && n=$MAXCHUNK
[ $n -gt $((total - next)) ] && n=$((total - next))
[ $n -lt $MINCHUNK ] && [ $n -lt $((total - next)) ] && exit 0
k=$(ls -d log_Dsort_* 2>/dev/null | wc -l); name=$(printf 'Dsort_%03d' "$k")
sed -n "$((next + 1)),$((next + n))p" $LIST > jobs_$name.txt
mkdir log_$name
out=$(condor_submit pass2.sub code=$HOME/x17rerun/code_9aef4870 jobfile=jobs_$name.txt logdir=log_$name \
      diag="$(cat diag.txt)" cpus=4 mem=4000 flavour=tomorrow maxmat=$n 2>&1)
if echo "$out" | grep -q 'submitted to cluster'; then
  cl=$(echo "$out" | sed -n 's/.*submitted to cluster \([0-9]*\).*/\1/p')
  echo $((next + n)) > $PTR
  log "$name: lines $((next + 1))-$((next + n)) of $total -> cluster $cl ($n jobs; our cores were $run running + $idl idle)"
else
  log "$name: submit FAILED, nothing advanced: $(echo "$out" | tr '\n' ' ' | cut -c1-400)"
  rmdir log_$name 2>/dev/null; rm -f jobs_$name.txt
  f=$(( $(cat feed_d.fails 2>/dev/null || echo 0) + 1 )); echo $f > feed_d.fails
  [ $f -ge 3 ] && { touch feed_d.stop; log "3 failed submits in a row: stopped (feed_d.stop)"; }
  exit 1
fi
rm -f feed_d.fails
