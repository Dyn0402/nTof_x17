#!/usr/bin/env bash
# lane4.sh -- after lane3: scint_stack arm D on r4 (the per-run fit needs all runs), web shards, pair_timing, det_a_scint, capsule_b12 data, track_passport
. /media/ucla/work/ntof_pass2/holistic2/redo/env.sh; cd $R
while pgrep -f "lane.sh lane[23] " >/dev/null || pgrep -f "do sleep 5; done; exec bash lane.sh lane3" >/dev/null; do sleep 5; done
cd $CODE; T() { local n=$1; shift; /usr/bin/time -f "TIME $n %es %MkB" nice "$@" > $BIG/ana_r4/logs/$n.log 2>&1 || echo "FAIL $n"; tail -1 $BIG/ana_r4/logs/$n.log; }
{ T b12data $PY sept26_prelim_analysis/capsule_b12.py data
T passport env X17_CALO_OUT=$BIG/calo_pp X17_SCINT_OUT=/media/dylan/data/x17/scint_stack $PY -m ntof_calorimetry.track_passport
T stack_D $PY -m ntof_scint_stack.ana --arms D --jobs 1
T pair_timing $PY -m sept26_prelim_analysis.pair_timing --workers 1
T det_a_scint $PY -m sept26_prelim_analysis.det_a_scint --jobs 1
T trackqa $PY -m sept26_prelim_analysis.trackqa_shards; } > $R/log/lane4.log 2>&1
