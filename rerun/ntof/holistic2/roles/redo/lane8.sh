#!/usr/bin/env bash
# lane8.sh -- after lane7: scint_stack arms A and C (the confirmation table changes, the efficiencies should not)
. /media/ucla/work/ntof_pass2/holistic2/redo/env.sh; while pgrep -f "lane7.sh" >/dev/null; do sleep 5; done; cd $CODE
/usr/bin/time -f "TIME stack_AC %es %MkB" nice $PY -m ntof_scint_stack.ana --arms AC --jobs 1 > $BIG/ana_r4/logs/stack_AC.log 2>&1; tail -1 $BIG/ana_r4/logs/stack_AC.log > $R/log/lane8.log
