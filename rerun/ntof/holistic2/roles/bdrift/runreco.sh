#!/bin/bash
# runreco.sh CLASS VARIANT(base|new|newplus)  -- reconstruct the event list of one velocity class with the production bundle or with the class bundle
cd /home/dylan/PycharmProjects/nTof_x17; W=/media/ucla/work/ntof_pass2/holistic2/bdrift; . $W/env.sh; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
c=$1; v=$2; B=$W/reco/bundle_$c; X=""; [ $v = base ] && B=/media/ucla/work/ntof_pass1/bundles/pf/B_E2_beam
[ $v = newplus ] && { X="--headon-rescue"; export WFT_DIAG=seed.SIG_FLOOR_LOCAL_MM=30; }
nice $PY rerun/ntof/ntof_reco.py --run 147 --subrun stat090_0003 --arm B --bundle $B --base $W/runs/ --events $W/reco/ev_$c.txt --jobs ${J:-2} $X --out $W/reco/${c}_$v.parquet > $W/reco/${c}_$v.log 2>&1
