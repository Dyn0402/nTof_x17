#!/bin/bash
# d2_checks.sh -- after floor30 was dropped on D (Dylan, 2026-12-02): check the D recipe of code 9aef4870 and wait for
# the A/C pass 2.  Run it on a machine that stays on:
#   nohup bash rerun/ntof/improve/phase4/condor_chain/d2_checks.sh > d2_checks.log 2>&1 &
# 4783317 = the 77 D test jobs on code_9aef4870 with no override (out/recipe2).  When it is out of the queue this packs
# stage2_recipe2D.tar and stage2_adopt1D.tar (the D part of adopt1 = headon + t0prior by WFT_DIAG) and submits
# p4chain_equiv.sub (recipe2D against adopt1D).  Then it waits for the A/C pass 2 (4783314-4783316).
# Nothing here submits the D pass 2: read the comparison, then run SUBMIT_D.txt in ~/x17rerun/ntof/pass2_2026-12-01/.
R() { timeout 400 ssh -o BatchMode=yes lxplus "$@" 2>&1 | grep -v "group ID"; }
waitc() {  # waitc <max polls> <sleep s> <cluster> [cluster ...]: until none of the clusters is in the queue
  local n=0 max=$1 s=$2; shift 2
  while [ $n -lt $max ]; do n=$((n+1))
    out=$(timeout 60 ssh -o BatchMode=yes lxplus "echo OK; condor_q $* -af ClusterId | sort | uniq -c | tr '\n' ' '" 2>/dev/null)
    if echo "$out" | grep -q '^OK'; then rest=$(echo "$out" | sed 1d | tr -d ' \n'); [ -z "$rest" ] && { echo "$(date '+%m-%d %H:%M') clusters $* done"; return 0; }; fi
    sleep $s
  done; echo "$(date '+%m-%d %H:%M') TIMEOUT waiting for $*"; return 1
}
T=/eos/experiment/ntof/data/x17/july_beam/Analysis_pass1/tests/phase4_77fb1d31
P=x17rerun/ntof/pass1/p4jobs_77fb1d31
waitc 60 900 4783317 || exit 1
R "cd ~/$P; l=log_recipe2_D/pass2.log; echo \"log_recipe2_D starts=\$(grep -c '^001 ' \$l) done=\$(grep -c '^005 ' \$l) exit0=\$(grep -A1 '^005 ' \$l | grep -c 'return value 0') held=\$(grep -c '^012 ' \$l)\"
   cd $T/out/recipe2 && tar -cf $T/chain/stage2_recipe2D.tar ./run104_D_L1 \$(ls -d ./run_*/*/D) && echo recipe2D \$(tar -tf $T/chain/stage2_recipe2D.tar | grep -c candidates.parquet) tables
   cd $T/out/adopt1 && tar -cf $T/chain/stage2_adopt1D.tar ./run104_D_L1 \$(ls -d ./run_*/*/D) && echo adopt1D \$(tar -tf $T/chain/stage2_adopt1D.tar | grep -c candidates.parquet) tables
   cd ~/$P/chain && condor_submit p4chain_equiv.sub code=\$HOME/x17rerun/code_77fb1d31 cfg=recipe2D base=adopt1D | tail -1"
sleep 1200
n=0; while [ $n -lt 16 ]; do n=$((n+1)); out=$(timeout 60 ssh -o BatchMode=yes lxplus 'echo OK; condor_q -af:j Args | grep -c "code_77fb1d31 recipe2D$"' 2>/dev/null); echo "$out" | grep -q '^OK' && [ "$(echo "$out" | sed 1d | tr -d ' \n')" = 0 ] && break; sleep 600; done
echo "$(date '+%m-%d %H:%M') equivalence job done"
R "cd ~/$P/chain; grep -A1 '^005 ' log_chain/chain.log | grep 'return value' | tail -1; ls -la --time-style=+%d-%H:%M $T/chain/out/ | grep recipe2D; \
   tar -xOf $T/chain/out/compare_recipe2D_vs_adopt1D.tar --wildcards '*recipe2D_vs_adopt1D_vs_ref_summary.txt' 2>/dev/null | sed -n '/=== chamber D/,/same-chamber/p' \
   || tar -tf $T/chain/out/compare_recipe2D_vs_adopt1D.tar | head"
waitc 400 1800 4783314 4783315 4783316 || exit 1
R "cd ~/x17rerun/ntof/pass2_2026-12-01; for d in log_testmatch_0 log_workday_0 log_workday_1; do l=\$d/pass2.log; echo \"\$d starts=\$(grep -c '^001 ' \$l) done=\$(grep -c '^005 ' \$l) exit0=\$(grep -A1 '^005 ' \$l | grep -c 'return value 0') held=\$(grep -c '^012 ' \$l)\"; done"
echo "$(date '+%m-%d %H:%M') A/C pass 2 out of the queue: read the equivalence above, then submit D (SUBMIT_D.txt)"
