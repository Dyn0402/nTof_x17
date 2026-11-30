#!/bin/bash
# refit_run.sh -- the production reconstruction of the 1,600 events with each of the seven bundles (about 4 min each, 10 jobs).
W=${WORK_DATA:-$HOME/x17_local}/nTof_x17
R=${SHARING_WORK:-$W/paper1_gap_sharing}/refit
cd "$(dirname "$0")/../../outliers" || exit 1
for v in base sx_hi sx_lo dy_hi dy_lo as_p as_m; do
  [ -f "$R/$v/events.parquet" ] && continue
  X17_BENCH_ROOT=$W/m3_pointing/bench X17_ANALYSIS_ROOT=$R/$v/Analysis WFT_PIVOT_START=1 WFT_COL_GUARD=0.01 nice -n 5 \
    ../../.venv/bin/python reco_subset.py sat_det3 --bundle "$R/$v/calib_bundle" --events "$R/events.csv" \
    --out "$R/$v/events.parquet" --jobs 10 > "$R/$v/reco.log" 2>&1
  echo "$v done $(date +%H:%M:%S) rc=$?" >> "$R/progress.txt"
done
