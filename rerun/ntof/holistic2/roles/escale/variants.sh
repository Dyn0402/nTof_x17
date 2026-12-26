#!/bin/bash
# even/odd fits, then one variant per hypothesis (all runs). 2 processes at most.
cd /media/ucla/work/ntof_pass2/holistic2/escale; P=/home/dylan/PycharmProjects/nTof_x17/.venv/bin/python
printf '%s\n' "even" "odd" "all birks=0" "all kC=0" "all kC=0.05" "all map=0" "all u_b12=0" "all u_mu=0" "all capt=0" "all u_h=0" | xargs -P 2 -I{} sh -c 'timeout 900 '$P' joint.py {} > "red/log_$(echo {} | tr " =" "__").txt" 2>&1'
echo done >> red/variants.done
