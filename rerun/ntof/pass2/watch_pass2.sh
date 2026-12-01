#!/bin/bash
# One-shot check of the n_TOF pass-2 condor clusters (the pass-1 checklist, ../condor/PASS1_WATCH.md, with the
# clusters read from the submission directory instead of hard-wired).
# Run ON LXPLUS, in the submission directory (the one that holds log_<chunk>/pass2.log):
#     bash watch_pass2.sh            status, starts against completions, holds, the requirements cycle (report only)
#     bash watch_pass2.sh --fix      also repair the requirements cycle with ../pass1/fix_req_cycle.sh all <cluster>
# It never removes, releases or resubmits a job.  Held jobs are listed with their reason: read it before acting.
FIX=$HOME/x17rerun/ntof/pass1/fix_req_cycle.sh
cd "$(dirname "$0")" || exit 1
echo "== $(date '+%F %T')  $(pwd)"
tot_s=0; tot_d=0
for l in log_*/pass2.log; do
  [ -f "$l" ] || continue
  d=$(dirname "$l")
  cl=$(grep -m1 '^000 ' "$l" | sed 's/^000 (\([0-9]*\)\..*/\1/')
  n=$(grep -c . "jobs_${d#log_}.txt" 2>/dev/null)
  s=$(grep -c '^001 ' "$l"); e=$(grep -c '^005 ' "$l"); h=$(grep -c '^012 ' "$l"); a=$(grep -c '^009 ' "$l")
  v=$(grep -c '^004 ' "$l")
  bad=$(grep -A1 '^005 ' "$l" | grep -c 'return value [1-9]\|signal')
  q=$(condor_q "$cl" -af JobStatus 2>/dev/null | sort | uniq -c | awk '{s=s" "$2"="$1} END{print s}')
  echo "$d  cluster $cl  jobs $n  starts $s  done $e (non-zero exit $bad)  evicted $v  held-events $h  aborted $a"
  echo "    in queue:${q:- (none)}   (1=idle 2=running 5=held)   log-dir entries $(ls "$d" | wc -l)"
  cyc=$(condor_q "$cl" -af:r Requirements PreVerRequirements 2>/dev/null | grep -c 'PreVerRequirements\|PreLocalRequirements.*PreLocalRequirements')
  if [ "$cyc" -gt 0 ]; then
    echo "    CYCLIC REQUIREMENT on $cyc jobs (they match no slot)"
    if [ "$1" = "--fix" ] && [ -x "$FIX" -o -f "$FIX" ]; then
      bash "$FIX" all "$cl"
      echo "    after repair: $(condor_q "$cl" -af:r Requirements PreVerRequirements | grep -c 'PreVerRequirements\|PreLocalRequirements.*PreLocalRequirements') still bad"
    fi
  fi
  held=$(condor_q "$cl" -hold -af ClusterId ProcId HoldReason 2>/dev/null)
  [ -n "$held" ] && { echo "    HELD (do not release before reading the reason):"; echo "$held" | head -10 | sed 's/^/      /'; }
  last=$(condor_q "$cl" -run -af JobCurrentStartDate 2>/dev/null | sort -n | tail -1)
  [ -n "$last" ] && echo "    latest job start: $(date -d @"$last" '+%F %T')"
  tot_s=$((tot_s + s)); tot_d=$((tot_d + e))
done
echo "total: starts $tot_s, done $tot_d"
condor_budget status 2>/dev/null | head -2
