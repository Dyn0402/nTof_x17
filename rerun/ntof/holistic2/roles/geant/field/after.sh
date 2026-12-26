# waits until fewer than 2 of my simulator runs are left, then runs the scattering check (never more than 2 processes)
while [ $(pgrep -cx mx17_full_sim) -ge 1 ] && pgrep -f "[-]o ./f[34] " > /dev/null; do sleep 5; done
nice bash nscat.sh > nscat.log 2>&1
