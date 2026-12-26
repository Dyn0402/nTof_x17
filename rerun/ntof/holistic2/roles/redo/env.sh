export WORK_DATA=/media/ucla/work X17_PASS=ntof_pass2 X17_PASS1=/media/ucla/work/ntof_pass2 X17_W_STRIP=35.1 X17_G4_W_MESH=35.1
export X17_PASS1_VIEW=${VIEW_:-stage3_r4} X17_TRIGGERS=/media/ucla/work/ntof_pass2/triggers LABEL=${LABEL_:-pass2r4}
export R=/media/ucla/work/ntof_pass2/holistic2/redo BIG=/media/dylan/data/x17/holistic2/redo
export X17_PASS1_ANA=${ANA_:-$BIG/ana_r4} X17_SEPT26_OUT=${ANA_:-$BIG/ana_r4} X17_CALO_OUT=${ANA_:-$BIG/ana_r4}/calorimetry X17_SCINT_OUT=${ANA_:-$BIG/ana_r4}/scint_stack
export CODE=$BIG/code PYTHONPATH=$BIG/code OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PY=/home/dylan/PycharmProjects/nTof_x17/.venv/bin/python
export RESOLUTION_OUT=rerun/ntof/stage3/resolution/resolution_$LABEL.csv SKIP="vt_view reco_tree g4_nose g4_ear2 ${SKIP_MORE:-}"
