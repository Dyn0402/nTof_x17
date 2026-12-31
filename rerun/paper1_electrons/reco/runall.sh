cd /media/ucla/work/claude-jobs/08e670c7/electrons_reco; PY=/home/dylan/PycharmProjects/nTof_x17/.venv/bin/python
for t in toy_0 muon_4000_0 toy_12 muon_4000_12 electron_3_0 electron_3_12 electron_8_0 electron_8_12 electron_4_0 electron_4_12 electron_6_0 electron_6_12 electron_12_0 electron_12_12 electron_16_0 electron_16_12; do $PY src/digi_reco.py run $t 1500 nom | grep -v overlay; done
for t in muon_4000_0 muon_4000_12 electron_3_0 electron_3_12 electron_8_0 electron_8_12; do $PY src/digi_reco.py run $t 1500 mis | grep -v overlay; done
echo ALLDONE
