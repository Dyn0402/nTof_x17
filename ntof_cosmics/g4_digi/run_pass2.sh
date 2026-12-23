#!/usr/bin/env bash
# Geant4 step libraries (or straight muons) through the n_TOF PASS-2 reconstruction (rerun/ntof/pass2/AUDIT_PLAN_2026-12-16.md,
# steps 6 and 8): simulation bundle (sim_bundle.py: kw 1, no bow, no maps), the pass-2 recipe, mesh at 35.1 mm, chambers at
# 239.6 mm, charge scale and x/y split set to pass-2 run_145/stat090_0000 (gated coincident tracks).  A and C.
#   JOBS=7 bash ntof_cosmics/g4_digi/run_pass2.sh muons 1000 [A|C]        the closure gate (then closure.py)
#   JOBS=14 bash ntof_cosmics/g4_digi/run_pass2.sh ear2_L19p5 100000 [A|C]
# Output: $WORK_DATA/ntof_pass2/g4_sim/{muons|g4}_<arm>_<tag>_pass2.parquet (never g4_digi/, which is a link to pass 1's)
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=. X17_G4_W_MESH=${X17_G4_W_MESH:-35.1} X17_W_STRIP=35.1
T=${1:-ear2_L19p5}; N=${2:-100000}; ARMS=${3:-A C}
P=${WORK_DATA:-/media/ucla/work}/ntof_pass2
D=${G4_STEPS_ROOT:-/media/dylan/data/x17/ntof_cosmics}
# the quiet overlay triggers: run_145/stat090_0000 tag 260805_14H06_000 in the decode the pass read (decoded_root_fa80c06, rr1_cm0 hits)
export WFT_BEAM_BASE=$P/overlay_runs/
export G4DIGI_OUT=$P/g4_sim G4DIGI_REDUCED=$D/g4_angle/neutrons_$T
mkdir -p "$G4DIGI_OUT/bundles"
for arm in $ARMS; do
  g=$([ $arm = A ] && echo 2 || echo 3); s=$([ $arm = A ] && echo 21 || echo 22)
  q=$([ $arm = A ] && echo 1710 || echo 1789); yx=$([ $arm = A ] && echo 1.041 || echo 1.014)
  B=$G4DIGI_OUT/bundles/${arm}_sim
  [ -f "$B/bundle.json" ] || .venv/bin/python ntof_cosmics/g4_digi/sim_bundle.py ${WORK_DATA:-/media/ucla/work}/ntof_pass1/bundles/pf/${arm}_E2_beam "$B"
  if [ "$T" = muons ]; then M=(muons); L=muons_${arm}_pass2; else M=(g4 --steps "$D"/g4_digi/steps_$T/*.parquet --g4-arm $g); L=g4_${arm}_${T}_pass2; fi
  .venv/bin/python ntof_cosmics/g4_digi/run_digi.py "${M[@]}" --arm $arm --bundle "$B" --recipe pass2 --n $N --jobs ${JOBS:-14} --seed $s \
      --label $L --t0-tracks $P/stage3_vt/tracks_run_145_stat090_0000.parquet --q-x-median $q --yx $yx > "$G4DIGI_OUT/$L.log" 2>&1
  grep -E "recipe|selection|events|rows" "$G4DIGI_OUT/$L.log"
done
