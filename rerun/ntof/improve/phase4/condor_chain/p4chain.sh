#!/bin/bash
# p4chain.sh <code_dir> <cfg> -- CAMPAIGN.md section 6 for one phase-4 configuration, as a condor job.
# Written 2026-12-01: the desktop (where stage3_chain.sh runs) was not available and the laptop has too little memory.
# It builds the analysis view of `ref` and of <cfg> with the commands of ../stage3_chain.sh (same order, same
# arguments, the spline map and the quality references of stage3_r3_final held fixed), then runs ../compare.py and
# ../compare_lines.py of <cfg> against ref.  For cfg = ref it compares ref with the baseline stage3_r3_final instead.
# For ringing and all it also applies the ringing rule of 2026-11-23 (quality_join --low-charge r28) and compares
# with ref under --low-charge q600.
# Inputs (packed on lxplus, staged with eosio, never through FUSE), under $T/chain/:
#   inputs_ctx.tar   context_r2/{stage1,trigtime}, bundles/pf, vt/, runs_cfg/, stage3_r3_final/quality_refs.json
#   inputs_r3.tar    the 15 baseline tables of stage3_r3_final (cfg = ref only)
#   stage2_<cfg>.tar the reconstruction outputs of the configuration (tests/phase4_<code>/out/<cfg>)
# Outputs to $T/chain/out/: compare_<cfg>.tar (the comparison tables and the chain logs), final_<cfg>.tar (the view).
# P4_BASE=<cfg2> compares <cfg> with <cfg2> instead of ref (an equivalence check: the recipe of a new code against the
# WFT_DIAG run of the same switches); the outputs are then named <cfg>_vs_<cfg2>.
# P4_SUBS / P4_JOBS / P4_NOUP=1 (no upload, keep the scratch dir) are for a smoke test on interactive lxplus.
set -u
CODE=$1; CFG=$2
CMPBASE=${P4_BASE:-ref}   # not "BASE": the LCG setup script sets a variable of that name
set +u; source /cvmfs/sft.cern.ch/lcg/views/LCG_110/x86_64-el9-gcc14-opt/setup.sh >/dev/null 2>&1; set -u
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 NTOF_X17_REPO=$CODE WFT_REPO=$CODE
S=${_CONDOR_SCRATCH_DIR:-/tmp/$USER/p4chain_$$}/w
export WORK_DATA=$S/work
P=$WORK_DATA/ntof_pass1
export X17_RUNS=$P/runs_cfg
# common/beam_july_paths.py needs a data tree to exist at import; stage 3 reads only run_config.json from it
export X17_ROOT=$P X17_BEAM_JULY=$P/beam_july
T=/eos/experiment/ntof/data/x17/july_beam/Analysis_pass1/tests/phase4_$(basename $CODE | sed 's/^code_//')
EOSIO=/afs/cern.ch/user/d/dneff/bin/eosio
PY=/afs/cern.ch/user/d/dneff/bin/lockpy
J=${P4_JOBS:-4}
COS=$(for i in 0 1 2 3 4 5 6 7 8 9; do printf ',run_149/cosbounce_cos_000%s' $i; done)
SUBS=${P4_SUBS:-run_145/stat090_0000,run_145/stat090_0001,run_145/stat090_0002,run_104/stat090_0003,run_139/stat090_0003$COS}
MAP=rerun/ntof/stage3/angle_map/angle_map_r3.json
REFS=$P/stage3_r3_final/quality_refs.json
say() { echo "[$(date +%H:%M:%S)] $*"; }
mkdir -p $P/beam_july $S/in $S/out/compare || exit 2
ln -sfn $P/runs_cfg $P/beam_july/runs
mkdir -p $P/stage3   # sept26_prelim_analysis/pass1_tracks.base() accepts a root only if it has stage3/ (compare_lines)
cd $CODE || exit 2

stage_in() {  # stage_in <tar name> <dir to unpack into>
  $EOSIO in $T/chain/$1 $S/in/ || return 1
  mkdir -p $2 && tar -C $2 -xf $S/in/$1 && rm -f $S/in/$1
}
say "inputs"
stage_in inputs_ctx.tar $P || exit 2
[ -f "$MAP" ] && [ -f "$REFS" ] || { echo "missing $MAP or $REFS"; exit 2; }
if [ $CFG = ref ]; then stage_in inputs_r3.tar $P || exit 2; fi

build() {  # build <cfg>: the commands of stage3_chain.sh
  local c=$1 D=$P/phase4/$1
  say "$c: stage 2"
  stage_in stage2_$c.tar $D/stage2 || return 2
  say "$c: $(find $D/stage2 -name '*.candidates.parquet' | wc -l) candidates tables; stage 3"
  $PY rerun/ntof/stage3/ntof_stage3.py --stage2 $D/stage2 --side $D/stage2 --tests $D/stage2 --rerun-dbeam $D/stage2 \
      --subruns $SUBS --stage1-dir $P/context_r2/stage1 --trigtime-dir $P/context_r2/trigtime --out $D/stage3 \
      --allow-missing --jobs $J || return 1
  say "$c: v(t) view"
  $PY rerun/ntof/stage3/vt_view.py --src $D/stage3 --out $D/vt --jobs $J || return 1
  say "$c: map view, censored-window cut, quality flags"
  $PY rerun/ntof/stage3/map_view.py --src $D/vt --out $D/final --map $MAP --jobs $J || return 1
  $PY rerun/ntof/stage3/censor_join.py --view $D/final --stage2 $D/stage2 --side $D/stage2 --tests $D/stage2 \
      --rerun-dbeam $D/stage2 --jobs $J || return 1
  cp $REFS $D/final/quality_refs.json
  $PY rerun/ntof/stage3/quality_join.py apply --view $D/final --jobs $J || return 1
  say "$c: $(ls $D/final/tracks_run_*.parquet | wc -l) tables"
  rm -rf $D/stage3 $D/vt
}
cmp_views() {  # cmp_views <cfg view> <ref view> <name>
  $PY rerun/ntof/improve/phase4/compare.py --cfg $1 --ref $2 --out $S/out/compare --name $3 > $S/out/compare/$3.compare.log 2>&1 \
      || { echo "compare FAILED $3"; tail -5 $S/out/compare/$3.compare.log; rc=4; }
  $PY rerun/ntof/improve/phase4/compare_lines.py --cfg $1 --ref $2 --out $S/out/compare --name $3 > $S/out/compare/$3.lines.log 2>&1 \
      || { echo "compare_lines FAILED $3"; tail -5 $S/out/compare/$3.lines.log; rc=4; }
}
rc=0
build $CMPBASE || { echo "$CMPBASE build failed"; rc=1; }
if [ $rc -eq 0 ] && [ $CFG != $CMPBASE ]; then build $CFG || { echo "$CFG build failed"; rc=1; }; fi
if [ $rc -eq 0 ]; then
  F=$P/phase4
  if [ $CFG = ref ]; then
    say "compare ref with the baseline stage3_r3_final"
    cmp_views $F/ref/final $P/stage3_r3_final ref_vs_r3final
  elif [ $CMPBASE != ref ]; then
    say "compare $CFG with $CMPBASE"
    cmp_views $F/$CFG/final $F/$CMPBASE/final ${CFG}_vs_$CMPBASE
  else
    say "compare $CFG with ref"
    cmp_views $F/$CFG/final $F/ref/final $CFG
  fi
  if [ $CMPBASE = ref ] && { [ $CFG = ringing ] || [ $CFG = all ]; }; then
    say "ringing rule: $CFG with r28 against ref with q600"
    cp -r $F/$CFG/final $F/$CFG/final_r28 && cp -r $F/ref/final $F/ref/final_q600
    $PY rerun/ntof/stage3/quality_join.py apply --view $F/$CFG/final_r28 --low-charge r28 --jobs $J > $S/out/compare/${CFG}_r28.apply.log 2>&1 || rc=4
    $PY rerun/ntof/stage3/quality_join.py apply --view $F/ref/final_q600 --low-charge q600 --jobs $J > $S/out/compare/ref_q600.apply.log 2>&1 || rc=4
    cmp_views $F/$CFG/final_r28 $F/ref/final_q600 ${CFG}_r28_vs_ref_q600
    cmp_views $F/$CFG/final_r28 $F/ref/final ${CFG}_r28
  fi
fi
say "outputs (rc $rc)"
if [ -z "${P4_NOUP:-}" ]; then
  rm -rf $S/out/compare/lines_*/__pycache__
  O=$CFG; [ $CMPBASE != ref ] && O=${CFG}_vs_$CMPBASE
  tar -C $S/out -cf $S/compare_$O.tar compare && $EOSIO out $S/compare_$O.tar $T/chain/out/compare_$O.tar || rc=3
  if [ -d $P/phase4/$CFG/final ]; then
    tar -C $P/phase4/$CFG -cf $S/final_$CFG.tar final $([ -d $P/phase4/$CFG/final_r28 ] && echo final_r28) \
      && $EOSIO out $S/final_$CFG.tar $T/chain/out/final_$CFG.tar || rc=3
  fi
  rm -rf $S
else
  echo "kept $S"
fi
exit $rc
