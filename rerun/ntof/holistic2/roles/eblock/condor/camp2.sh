#!/bin/bash
# camp.sh <i>: job i of the campaign map of recovery times
set -u; H=/afs/cern.ch/user/d/dneff; CODE=$H/x17rerun/code_eblock1226b; Q=$H/x17rerun/ntof/eblock/camp; O=/eos/experiment/ntof/data/x17/eblock_test_2026-12-26
set +u; source /cvmfs/sft.cern.ch/lcg/views/LCG_110/x86_64-el9-gcc14-opt/setup.sh >/dev/null 2>&1; set -u
W=${_CONDOR_SCRATCH_DIR:-/tmp/$USER/camp_$$}/w; mkdir -p $W; cd $W
$H/bin/eosio in $O/camp_trig.parquet . || exit 2
export PYTHONPATH=$CODE:$Q PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
$H/bin/lockpy $Q/camp_job2.py $Q/camp_$1.txt $1 $CODE; rc=$?
if [ $rc -eq 0 ]; then for f in ch pulse meta; do $H/bin/eosio out ${f}_$1.parquet $O/camp/${f}_$1.parquet || rc=3; done; fi
cd /; rm -rf $W; exit $rc
