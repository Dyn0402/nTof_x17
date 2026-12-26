#!/bin/bash
cd /media/ucla/work/ntof_pass2/holistic2/lifetime
while true; do rsync -aq --exclude='*.tmp.npz' lxplus:/tmp/dneff_lt/red/ red/; rsync -aq lxplus:/tmp/dneff_lt/log.txt lx/log.txt; grep -q ALLDONE lx/log.txt && break; sleep 300; done
