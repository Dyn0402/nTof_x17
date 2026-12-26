#!/usr/bin/env bash
# mkpatch.sh -- code.patch: my private files against main (git format), checked with git apply --check on main
REPO=/home/dylan/PycharmProjects/nTof_x17; C=/media/dylan/data/x17/holistic2/redo/code; O=/media/ucla/work/ntof_pass2/holistic2/redo
F="sept26_prelim_analysis/det_a_intra.py sept26_prelim_analysis/same_chamber_compare.py sept26_prelim_analysis/scintillators.py ntof_calorimetry/track_passport.py ntof_calorimetry/make_passport_report.py ntof_calorimetry/make_passport_deck.py $(cat $O/extra_files.txt 2>/dev/null)"
: > $O/code.patch; for f in $F; do diff -u --label a/$f --label b/$f $REPO/$f $C/$f | sed "1i diff --git a/$f b/$f" >> $O/code.patch; done
[ -f $O/AFFECTED_new.md ] && { f=rerun/ntof/pass2/pair_deficit/AFFECTED.md; diff -u --label a/$f --label b/$f $REPO/$f $O/AFFECTED_new.md | sed "1i diff --git a/$f b/$f" > $O/affected.patch; git -C $REPO apply --check $O/affected.patch && echo affected ok; }
git -C $REPO apply --check $O/code.patch && echo code ok; grep -c "^diff" $O/code.patch
