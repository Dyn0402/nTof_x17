. ./env.sh; A="--run 145 --subrun stat090_0000 --arm D --bundle /media/ucla/work/ntof_pass1/bundles/pf/D_E2_beam_L1 --base inj/runs --tag 260805_14H06_000 --jobs 1 --events inj/events.txt"
LIVE=1 $PY reco_live.py $A --out inj/out/live.parquet > inj/live.log 2>&1 &
LIVE=0 $PY reco_live.py $A --seed waveform --out inj/out/pass2.parquet > inj/pass2.log 2>&1 &
wait
