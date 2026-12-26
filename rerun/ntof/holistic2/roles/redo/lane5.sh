#!/usr/bin/env bash
# lane5.sh -- after lane4: pair_timing and det_a_scint on r4 for two runs, with the OLD slim export against the complete one (same tables), to isolate the export
. /media/ucla/work/ntof_pass2/holistic2/redo/env.sh; cd $CODE; while pgrep -f "lane4.sh" >/dev/null; do sleep 5; done
OLD=/media/dylan/data/x17/sept26_prelim/slim
{ for k in old new; do d=$BIG/exp_$k; mkdir -p $d/logs; for x in ipc slim stage0 stage1 stage3_pass1 reco_pass1 trigtime channel_masks noisy_channels hot_strata; do ln -sfn $(readlink -f $BIG/ana_r4/$x) $d/$x; done
 export X17_PASS1_ANA=$d X17_SEPT26_OUT=$d; if [ $k = old ]; then export X17_SLIM=$OLD; else unset X17_SLIM; fi
 for m in "pair_timing --workers 1" "det_a_scint --jobs 1"; do echo "== $k $m"; nice $PY -m sept26_prelim_analysis.${m} --runs run_110,run_114 > $d/logs/${m%% *}.log 2>&1 || echo FAIL; done; done; echo done; } > $R/log/lane5.log 2>&1
