#!/bin/bash
cd /media/ucla/work/ntof_pass2/holistic2/escale; P=/home/dylan/PycharmProjects/nTof_x17/.venv/bin/python
printf '%s\n' "all hb=1" "all N=850" "all N=1000" "all u_cs=0 u_y=0" | xargs -P 2 -I{} sh -c 'timeout 900 '$P' joint.py {} > "red/log_$(echo {} | tr " =" "__").txt" 2>&1'
echo done > red/variants2.done
