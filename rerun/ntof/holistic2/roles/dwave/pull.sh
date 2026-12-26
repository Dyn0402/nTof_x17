# pull.sh -- copy the test outputs from EOS (Kerberos, no lxplus) to live/ and era/ (adler32 checked)
cd /media/ucla/work/ntof_pass2/holistic2/dwave; B=/eos/experiment/ntof/data/x17/dwave_test_2026-12-26; a=()
for f in $(~/.venvs/xrd/bin/python eosls.py $B | grep -E "candidates.parquet|meta.json" | grep -v -e /chunk -e /window/ -e trigger_times); do o=${f#$B/}; case $o in era/*) ;; *) o=live/$o;; esac; [ -s "$o" ] || a+=("$f" "$PWD/$o"); done
[ ${#a[@]} -gt 0 ] && ~/.venvs/xrd/bin/python /home/dylan/PycharmProjects/nTof_x17/ntof_gamma_flash/eosget.py "${a[@]}"
ls live/run_*/*/D/*candidates* era/run_*/*/D/*candidates* | wc -l
