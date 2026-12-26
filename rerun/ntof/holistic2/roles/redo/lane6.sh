#!/usr/bin/env bash
# lane6.sh -- after lane5: the two steps that needed the slims of run_145 (patched read_slim), and run_145 on the present view with the same patch (label now145) to compare like with like
cd /media/ucla/work/ntof_pass2/holistic2/redo; while pgrep -f "lane5.sh" >/dev/null; do sleep 5; done
bash lane.sh lane6 chamber_b scintillators
