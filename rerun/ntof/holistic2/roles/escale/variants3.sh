cd /media/ucla/work/ntof_pass2/holistic2/escale
{ for o in "r even u_h=0" "q6 even" "q6 even u_h=0" "r all" "q6 all" "r odd" "r all birks=0" "r all kC=0" "r all kC=0.05" "r all map=0" "r all u_mu=0" "r all hb=1" "r all capt=0" "r all u_h=0" "r all u_b12=0"; do echo "$o"; done; } | xargs -P 1 -L 1 bash -c 'POSE=$0 /home/dylan/PycharmProjects/nTof_x17/.venv/bin/python joint.py "$@" > red/f_$0_$(echo "$@"|tr " =" "__").txt 2>&1'
echo ALLDONE > red/variants3.done
