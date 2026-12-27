#!/usr/bin/env bash
# DOWNSTREAM.sh -- the downstream analysis on n_TOF pass 2 (audit plan step 5), on the desktop.
#
#   bash rerun/ntof/pass2/DOWNSTREAM.sh [step ...]
#
# Root $WORK_DATA/ntof_pass2: stage3 -> d239/stage3 (EOS Analysis_pass2/stage3), stage3_vt -> d239/final (the analysis view:
# v(t) angles, r3 spline map, censored window, quality flags r28 + B box), reco_tree (reco_tree.py on ledger_canon_pass2.json),
# g4_digi -> the pass-1 Geant4 digitisation (old chamber; the new library waits for Paper I).  Outputs in ntof_pass2/ana.
# Runs rerun/ntof/PASS1_DOWNSTREAM.sh without the steps that build the view and the reco tree (done) and the two Geant4 steps.
set -euo pipefail
cd "$(dirname "$0")/../../.."
export WORK_DATA=${WORK_DATA:-/media/ucla/work} X17_PASS=ntof_pass2
export X17_W_STRIP=35.1 X17_PASS1=$WORK_DATA/ntof_pass2 LABEL=${LABEL:-pass2} RESOLUTION_OUT=${RESOLUTION_OUT:-rerun/ntof/stage3/resolution/resolution_pass2.csv}
# the analysis view since 2026-12-27 (rerun/ntof/pass2/r5/README.md); its outputs go next to those made from stage3_vt (ana/)
export X17_PASS1_VIEW=${X17_PASS1_VIEW:-stage3_r5} X17_PASS1_ANA=${X17_PASS1_ANA:-$X17_PASS1/ana_r5}
export SKIP="vt_view reco_tree g4_nose g4_ear2 ${SKIP_MORE:-}"
for d in stage3 $X17_PASS1_VIEW reco_tree g4_digi; do [ -e "$X17_PASS1/$d" ] || { echo "missing $X17_PASS1/$d"; exit 1; }; done
exec bash rerun/ntof/PASS1_DOWNSTREAM.sh "$@"
