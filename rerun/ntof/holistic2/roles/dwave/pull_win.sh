# pull_win.sh -- copy the window test (rule on) from EOS to live_win/
cd /media/ucla/work/ntof_pass2/holistic2/dwave; B=/eos/experiment/ntof/data/x17/dwave_test_2026-12-26/window; a=()
for f in $(~/.venvs/xrd/bin/python eosls.py $B | grep -E "candidates.parquet|meta.json"); do o=live_win/${f#$B/}; [ -s "$o" ] || { mkdir -p $(dirname $o); a+=("$f" "$PWD/$o"); }; done
[ ${#a[@]} -gt 0 ] && ~/.venvs/xrd/bin/python /home/dylan/PycharmProjects/nTof_x17/ntof_gamma_flash/eosget.py "${a[@]}"
find live_win -name "*candidates*" | wc -l
