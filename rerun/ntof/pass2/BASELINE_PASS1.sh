#!/usr/bin/env bash
# BASELINE_PASS1.sh -- the pass-1 side of the pass-2 before/after, on today's code and the same view recipe as pass 2:
# pass-1 stage3_r3_final (r3 spline map) with the quality flags of pass 2 as far as pass 1 allows (--b-box-cut, and
# --low-charge q600: the pass-1 form of the rule, since r28 needs x/y_n_sig5, which only pass-2 code writes), downstream into
# $WORK_DATA/ntof_pass1/ana_base.  So a number that moves between ana_base and ntof_pass2/ana moves because of the pass-2
# reconstruction and the chamber distance, not because of a code fix, the map version or the flags.
set -euo pipefail
cd "$(dirname "$0")/../../.."
export WORK_DATA=${WORK_DATA:-/media/ucla/work}; P1=$WORK_DATA/ntof_pass1; V=$P1/stage3_base
if [ ! -f "$V/.flags_done" ]; then
  rm -rf "$V" "$V.part"; cp -r "$P1/stage3_r3_final" "$V.part"; mv "$V.part" "$V"
  .venv/bin/python rerun/ntof/stage3/quality_join.py refs --view "$V" | tail -2
  .venv/bin/python rerun/ntof/stage3/quality_join.py apply --view "$V" --jobs 8 --low-charge q600 --b-box-cut | tail -2
  touch "$V/.flags_done"
fi
export X17_PASS=ntof_pass1 X17_PASS1=$P1 X17_PASS1_VIEW=stage3_base X17_PASS1_ANA=$P1/ana_base LABEL=pass1base \
       RESOLUTION_OUT=rerun/ntof/stage3/resolution/resolution_pass1base.csv X17_W_STRIP=30.1 \
       SKIP="vt_view reco_tree g4_nose g4_ear2 ${SKIP_MORE:-}"
exec bash rerun/ntof/PASS1_DOWNSTREAM.sh "$@"
