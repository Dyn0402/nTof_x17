# pull.sh -- copy the test outputs from EOS (Kerberos, no lxplus) to live/ and era/ (adler32 checked)
cd /media/ucla/work/ntof_pass2/holistic2/eblock; B=/eos/experiment/ntof/data/x17/eblock_test_2026-12-26; a=()
for f in $(~/.venvs/xrd/bin/python ../dwave/eosls.py $B | grep -E "candidates.parquet|meta.json" | cat); do o=${f#$B/}; o=out/$o; [ -s "$o" ] || a+=("$f" "$PWD/$o"); done
[ ${#a[@]} -gt 0 ] && ~/.venvs/xrd/bin/python /home/dylan/PycharmProjects/nTof_x17/ntof_gamma_flash/eosget.py "${a[@]}"
ls out/*/run_*/*/*/*candidates* | wc -l
