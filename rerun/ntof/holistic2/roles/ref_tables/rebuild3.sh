# rebuild the affected sub-runs with the patched builder, into $1 (default: this folder)
HERE=/media/ucla/work/ntof_pass2/holistic2/ref_tables; . $HERE/env.sh; T=${REPO_DIR:?give a repo with the patch applied}; export PYTHONPATH=$T X17_R4_OUT=${1:-$HERE/r4_fixed}; unset X17_R4_CAL; mkdir -p $X17_R4_OUT; cd /media/ucla/work/ntof_pass2/holistic2/tables
for s in run_116_stat090_0000 run_79_stat090_0008 run_162_stat090_0000; do $PY $T/rerun/ntof/pass2/r4/build.py --only tracks_$s; done
