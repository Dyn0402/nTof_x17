#!/bin/bash
cd /media/ucla/work/ntof_pass2/holistic/yields
while true; do rsync -aq --include='*_??????.npz' --include=log.txt --exclude='*' lxplus:/tmp/dneff_yields/ coinc/ ; grep -q DONE coinc/log.txt && break; sleep 240; done
