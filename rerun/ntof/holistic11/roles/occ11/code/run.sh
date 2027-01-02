#!/bin/bash
# run.sh -- all tables and figures from the Geant4 outputs
P="$HOME/PycharmProjects/nTof_x17/.venv/bin/python -W ignore"; cd "$(dirname "$0")"
$P occ.py h > /tmp/occ_h.txt; $P occ.py n > /tmp/occ_n.txt; $P trk.py h > /tmp/trk_h.txt; $P recoil.py > /tmp/rec.txt; $P mix.py > /tmp/mix.txt; $P model.py > /tmp/model.txt; $P figs.py
