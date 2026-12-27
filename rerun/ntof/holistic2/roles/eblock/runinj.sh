. ./env.sh; export PYTHONPATH=$EB/code; cd $EB; mkdir -p inj/out
for a in A C; do A="--run 145 --subrun stat090_0000 --arm $a --bundle /media/ucla/work/ntof_pass1/bundles/pf/${a}_E2_beam --base inj/runs --tag 260805_14H06_003 --jobs 1 --events inj/events_$a.txt"
echo "$A --ringing live_cm_ac --out inj/out/ac_$a.parquet"; echo "$A --ringing deflect_hits --seed waveform --out inj/out/pass2_$a.parquet"; done | xargs -P2 -L1 $PY code/rerun/ntof/ntof_reco.py > log/inj.log 2>&1
