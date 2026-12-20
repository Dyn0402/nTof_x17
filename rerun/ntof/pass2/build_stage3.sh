#!/usr/bin/env bash
# build_stage3.sh -- stage 3 of n_TOF pass 2 at one chamber distance, then the unmapped v(t) view.  Resumable.
#
#   build_stage3.sh 35.1 $WORK_DATA/ntof_pass2/d239 [extra ntof_stage3.py args, e.g. --runs 145,149]
#
# Argument 1 is W_STRIP [mm], window face -> strip plane: 30.1 = chambers at 234.6/234.1 mm, 35.1 = 239.6/239.1 mm.
# kappa must be the fit made at the same distance ($WORK_DATA/ntof_pass2/kappa/d234|d239; vt_join refuses a mismatch).
# A, C and D come from pass 2 and B from pass 1 (rerun/ntof/ledger_canon_pass2.json); stage 1 and the trigger times from context_r2.
# Then: run_r3_chain.sh with SRC_VT=<out>/stage3_vt and X17_W_STRIP exported to the same value.
set -euo pipefail
cd "$(dirname "$0")/../../.."
W=${1:?W_STRIP}; OUT=${2:?out dir}; shift 2
WORK_DATA=${WORK_DATA:-/media/ucla/work}; P1=$WORK_DATA/ntof_pass1; P2=$WORK_DATA/ntof_pass2
case $W in 30.1) K=d234;; 35.1) K=d239;; *) echo "no kappa fit for W_STRIP=$W"; exit 1;; esac
export X17_W_STRIP=$W X17_KAPPA_FILE=$P2/kappa/$K/vt_kappa.json OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
JOBS=${JOBS:-8}; PY="nice -n 10 .venv/bin/python"; mkdir -p "$OUT"
echo "[$(date +%F' '%T)] W_STRIP=$W kappa=$X17_KAPPA_FILE git $(git rev-parse --short HEAD) -> $OUT"
$PY -W ignore rerun/ntof/stage3/ntof_stage3.py --canon rerun/ntof/ledger_canon_pass2.json --stage2 "$P2/stage2" \
    --side /nonexistent --tests /nonexistent --rerun-dbeam /nonexistent --pass1-stage2 "$P1/stage2" \
    --stage1-dir "$P1/context_r2/stage1" --trigtime-dir "$P1/context_r2/trigtime" --jobs "$JOBS" --out "$OUT/stage3" "$@"
$PY rerun/ntof/stage3/vt_view.py --src "$OUT/stage3" --out "$OUT/stage3_vt" --jobs "$JOBS" | tail -1
echo "[$(date +%F' '%T)] done: $(ls "$OUT"/stage3_vt/*.parquet | wc -l) tables"
