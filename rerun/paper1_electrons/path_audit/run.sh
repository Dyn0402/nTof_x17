O=/media/ucla/work/claude-jobs/08e670c7/electrons_audit; . ~/Software/geant4-11.4.3/bin/geant4.sh
run(){ /tmp/electrons_audit_build/ga $2 $3 $4 $O/out/$1.bin $5 30 0.1 $6 > $O/out/$1.log 2>&1 && echo ok $1; }
export -f run; export O
printf '%s\n' "e2 e- 2 50000 11 0" "e3 e- 3 50000 12 0" "e4 e- 4 50000 13 0" "e6 e- 6 50000 14 0" "e8 e- 8 50000 15 0" "e12 e- 12 50000 16 0" "e16 e- 16 50000 17 0" "p3 e+ 3 50000 18 0" "p8 e+ 8 50000 19 0" "mu4 mu- 4000 50000 20 0" "mu1 mu- 1000 50000 21 0" "e3t e- 3 50000 22 0.3" "e8t e- 8 50000 23 0.3" "mu4t mu- 4000 50000 24 0.3" "p2 e+ 2 50000 25 0" | xargs -P 6 -L1 bash -c 'run "$@"' _
