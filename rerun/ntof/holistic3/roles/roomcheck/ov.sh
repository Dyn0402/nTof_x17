# ov.sh photo out only [extra args]
cd /media/ucla/work/ntof_pass2/holistic3/roomcheck/model; n=$1; o=$2; s=$3; shift 3; EAR2_PHOTOS=../ph /home/dylan/PycharmProjects/nTof_x17/.venv/bin/python photo.py overlay $n ../crops/$o --poses ../poses.json --day 2026-07-20 --only "$s" "$@"
