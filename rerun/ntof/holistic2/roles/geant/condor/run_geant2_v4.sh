#!/usr/bin/env bash
# run_geant2_v4.sh -- one job: 12B decays (--ion 5:12), production pose of 26 December (beam offset 10,4.5 mm: capsule x -15.2, z -8.1 mm) -> skimmed ROOT -> reduce_ev_v3.py tables.  Works in the scratch dir, outputs to EOS with eosio (checksummed); nothing goes through /eos FUSE.
#   args: <tag> <n decays> <seed> <pixe off|k|full> <vertex library in data/geometry> <vertex volume, ALL = every row> <eos dir> <steps 0|1> <density factor of the capsule wrap>
set -eo pipefail
TAG=$1; NEV=$2; SEED=$3; PIXE=$4; LIB=$5; VOL=$6; OUT=$7; STEPS=$8; WRAP=$9; [ "$VOL" = ALL ] && VOL=""
D=/afs/cern.ch/work/d/dneff/git/x17_geant2_1226; L=$D/MX17_Full_Geant; EXE=$D/bin/mx17_full_sim_geant2_v2; EOSIO=/afs/cern.ch/user/d/dneff/bin/eosio
cd "${_CONDOR_SCRATCH_DIR:-$PWD}"; echo "node $(hostname) $* start $(date)"
( set +u; source $L/scripts/setup_lxplus.sh > /dev/null 2>&1
  /usr/bin/time -f "g4 user %U s wall %e s max %M kB" $EXE -t 1 -n $NEV -o ./$TAG -s $SEED -g ArIso9010 --ion 5:12 --pair-vertex-lib $L/data/geometry/$LIB --pair-vertex-vol "$VOL" --capsule-pose -15.2,-35,-8.1,-0.020,0.111 \
     --mechanics $L/data/geometry/ntof_mechanics_g4.csv --drift-gaps 26.7,31.4,27.7,29.1 --gas-pressure-torr 720.8 --cfrp-scale $WRAP --pixe $PIXE --skim 0.2:1.5 > $TAG.g4.log 2>&1 ) || { echo "mx17_full_sim failed"; tail -40 $TAG.g4.log; exit 1; }
need() { grep -q -- "$1" $TAG.g4.log || { echo "missing in log: $1"; tail -40 $TAG.g4.log; exit 1; }; }
need "Run Summary"; case $WRAP in 1.0) if grep -q -- "--cfrp-scale: capsule" $TAG.g4.log; then echo "wrap is scaled but should not be"; exit 1; fi;; 1.6) need "capsule wrap density 2.48";; *) echo "wrap factor $WRAP not foreseen"; exit 1;; esac; need "--mechanics: placed"; need "--capsule-pose: tip at (-14.5044"; need "PIXE     : $PIXE"; [ $PIXE != k ] || need "KXrayProcess: K X-rays"
[ "$(grep -c "Drift gap    : arm" $TAG.g4.log)" = 4 ] || { echo "drift gaps not applied"; exit 1; }
[ "$(tail -1 ${TAG}_skim.csv | cut -d, -f1)" = "$NEV" ] || { echo "event count $(cat ${TAG}_skim.csv)"; exit 1; }
O=""; [ "$STEPS" = 1 ] && O=--steps
( set +u; source /cvmfs/sft.cern.ch/lcg/views/LCG_106/x86_64-el9-gcc13-opt/setup.sh > /dev/null 2>&1; /usr/bin/time -f "reduce user %U s wall %e s max %M kB" python3 $D/reduce_ev_v3.py ${TAG}_t0.root $TAG $O && python3 $D/check_job.py $TAG )
ls -la ${TAG}*; grep "g4 user\|--skim\|vertices" $TAG.g4.log
for f in ${TAG}_events ${TAG}_arms ${TAG}_tracks ${TAG}_xray $([ "$STEPS" = 1 ] && echo ${TAG}_steps); do $EOSIO out $f.parquet $OUT/$f.parquet; done; $EOSIO out ${TAG}_skim.csv $OUT/${TAG}_skim.csv
rm -f ${TAG}*; echo "job done $(date)"
