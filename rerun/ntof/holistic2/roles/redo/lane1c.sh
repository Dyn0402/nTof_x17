#!/usr/bin/env bash
# lane1c.sh -- the same-chamber steps without absorbed X-rays and noise corners (X17_DROP_POINTS=1), after lane1b; late windows only (the all-ToF tables are not needed for the pair fraction)
cd /media/ucla/work/ntof_pass2/holistic2/redo; while pgrep -f "lane.sh lane1b " >/dev/null; do sleep 5; done
X17_DROP_POINTS=1 ANA_=/media/dylan/data/x17/holistic2/redo/ana_r4np bash lane.sh lane1c sc_events sc_late_A sc_late_C sc_cmp
