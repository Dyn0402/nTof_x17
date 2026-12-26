cd /media/ucla/work/ntof_pass2/holistic2/escale; while pgrep -f "python joint.py" >/dev/null; do sleep 2; done
printf '%s\n' "kC=0" "kC=0.05" "map=1" "map=2" "u_mu=0" "hb=1" "capt=0" "u_h=0" "u_b12=0" | xargs -P 2 -I{} sh -c 'POSE=r /home/dylan/PycharmProjects/nTof_x17/.venv/bin/python joint.py all {} > "red/f_r_all_{}.txt" 2>&1'
touch red/variants5.done
