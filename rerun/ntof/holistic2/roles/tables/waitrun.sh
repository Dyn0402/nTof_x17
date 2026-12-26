# waits for runall.sh by its process id; ends when it ends, for whatever reason
while pgrep -f "bash runall.sh" >/dev/null; do sleep 5; done; cat /media/ucla/work/ntof_pass2/holistic2/tables/runall.log
