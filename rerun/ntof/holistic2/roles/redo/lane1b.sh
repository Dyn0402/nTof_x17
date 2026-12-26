#!/usr/bin/env bash
# lane1b.sh -- same-chamber steps on r4, with the points (as r4 is) and without them (X17_DROP_POINTS=1); waits for lane1 (imaging)
cd /media/ucla/work/ntof_pass2/holistic2/redo
while pgrep -f "lane.sh lane1 " >/dev/null; do sleep 5; done
bash lane.sh lane1b sc_late_A sc_late_C sc_A sc_C sc_events sc_phys sc_cmp
X17_DROP_POINTS=1 ANA_=/media/dylan/data/x17/holistic2/redo/ana_r4np bash lane.sh lane1c sc_late_A sc_late_C sc_A sc_C sc_events sc_phys sc_cmp
