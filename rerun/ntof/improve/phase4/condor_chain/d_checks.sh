#!/bin/bash
# d_checks.sh -- wait for the D runs of 2026-12-01 and launch their comparisons (run it on a machine that stays on:
#   nohup bash rerun/ntof/improve/phase4/condor_chain/d_checks.sh > d_checks.log 2>&1 &
# Clusters: 4782100 adopt1 D (headon+t0prior), 4782101 adopt2 D (+floor30), 4782804 recipe D (code 6561d588, no
# override), 4781570 the long run_79/81 rows.  It packs the stage-2 tars on EOS, submits p4chain.sh for adopt1 (A, C, D
# against ref), adopt2 (D against ref) and recipeD against adopt2 (the D equivalence), and lists the result tars.
# Nothing here submits pass 2.
R() { timeout 400 ssh -o BatchMode=yes lxplus "$@" 2>&1 | grep -v "group ID"; }
waitc() {  # waitc <max polls> <cluster> [cluster ...]: until none of the clusters is in the queue
  local n=0 max=$1; shift
  while [ $n -lt $max ]; do n=$((n+1))
    out=$(timeout 60 ssh -o BatchMode=yes lxplus "echo OK; condor_q $* -af ClusterId | sort | uniq -c | tr '\n' ' '" 2>/dev/null)
    if echo "$out" | grep -q '^OK'; then rest=$(echo "$out" | sed 1d | tr -d ' \n'); [ -z "$rest" ] && { echo "$(date +%H:%M) clusters $* done"; return 0; }; fi
    sleep 900
  done; echo "$(date +%H:%M) TIMEOUT waiting for $*"; return 1
}
T=/eos/experiment/ntof/data/x17/july_beam/Analysis_pass1/tests/phase4_77fb1d31
P=x17rerun/ntof/pass1/p4jobs_77fb1d31
waitc 40 4782100 4782101 || exit 1
R "cd ~/$P; for d in log_adopt1_D log_adopt2_D; do l=\$d/phase4.log; echo \"\$d starts=\$(grep -c '^001 ' \$l) done=\$(grep -c '^005 ' \$l) exit0=\$(grep -A1 '^005 ' \$l | grep -c 'return value 0') held=\$(grep -c '^012 ' \$l)\"; done
   cd $T/out/adopt1 && tar -cf $T/chain/stage2_adopt1.tar . && echo adopt1 \$(tar -tf $T/chain/stage2_adopt1.tar | grep -c candidates.parquet) tables
   cd $T/out/adopt2 && tar -cf $T/chain/stage2_adopt2.tar . && echo adopt2 \$(tar -tf $T/chain/stage2_adopt2.tar | grep -c candidates.parquet) tables
   cd ~/$P/chain && sed -n '1,/^queue/p' p4chain.sub | sed 's/^queue.*/queue cfg from (/' > p4chain_D.sub && printf '  adopt1\n  adopt2\n)\n' >> p4chain_D.sub && condor_submit p4chain_D.sub code=\$HOME/x17rerun/code_77fb1d31 | tail -1"
waitc 40 4782804 4781570 || exit 1
R "cd ~/$P; for d in log_recipe_D log_long_all; do l=\$(ls \$d/*.log | head -1); echo \"\$d starts=\$(grep -c '^001 ' \$l) done=\$(grep -c '^005 ' \$l) exit0=\$(grep -A1 '^005 ' \$l | grep -c 'return value 0') held=\$(grep -c '^012 ' \$l)\"; done
   cd $T/out/recipe && tar -cf $T/chain/stage2_recipeD.tar ./run104_D_L1 \$(ls -d ./run_*/*/D) && echo recipeD \$(tar -tf $T/chain/stage2_recipeD.tar | grep -c candidates.parquet) tables
   cd ~/$P/chain && condor_submit p4chain_equiv.sub code=\$HOME/x17rerun/code_77fb1d31 cfg=recipeD base=adopt2 | tail -1"
sleep 1200
n=0; while [ $n -lt 16 ]; do n=$((n+1)); out=$(timeout 60 ssh -o BatchMode=yes lxplus 'echo OK; condor_q -af:j Args | grep -c "code_77fb1d31 \(adopt1\|adopt2\|recipeD\)$"' 2>/dev/null); echo "$out" | grep -q '^OK' && [ "$(echo "$out" | sed 1d | tr -d ' \n')" = 0 ] && break; sleep 600; done
echo "$(date +%H:%M) chain jobs done"
R "cd ~/$P/chain; grep -A1 '^005 ' log_chain/chain.log | grep 'return value' | tail -3; ls -la --time-style=+%d-%H:%M $T/chain/out/ | grep 'compare_\(adopt\|recipe\)'"
