cd /media/ucla/work/ntof_pass2/holistic2/csecond
X=~/.venvs/xrd/bin/python; G=/home/dylan/PycharmProjects/nTof_x17/ntof_gamma_flash; B=/eos/experiment/ntof/data/x17/july_beam/runs
a=()
for z in "run_116 stat090_0022 260801_15H16_006" "run_116 stat090_0022 260801_15H16_008" "run_156 stat090_0000 260808_08H26_002" "run_156 stat090_0000 260808_08H26_005"; do set -- $z
 for f in 03 04 07 08; do n=Mx17_$2_datrun_$3_$f.root; a+=($B/$1/$2/decoded_root/$n $PWD/runs/$1/$2/decoded_root/$n); done
 n=Mx17_$2_datrun_$3_feu-combined_hits.root; a+=($B/$1/$2/combined_hits_root/$n $PWD/runs/$1/$2/combined_hits_root/$n)
done
for r in run_116 run_156; do a+=($B/$r/run_config.json $PWD/runs/$r/run_config.json); done
$X $G/eosget.py "${a[@]}"
