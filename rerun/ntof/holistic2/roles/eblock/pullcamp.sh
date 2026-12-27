# pullcamp.sh -- campaign fits from EOS to camp/
cd /media/ucla/work/ntof_pass2/holistic2/eblock; B=/eos/experiment/ntof/data/x17/eblock_test_2026-12-26/camp; a=()
for f in $(~/.venvs/xrd/bin/python ../dwave/eosls.py $B | grep parquet); do o=camp/$(basename $f); [ -s $o ] || a+=("$f" "$PWD/$o"); done
[ ${#a[@]} -gt 0 ] && ~/.venvs/xrd/bin/python /home/dylan/PycharmProjects/nTof_x17/ntof_gamma_flash/eosget.py "${a[@]}"; ls camp | wc -l
