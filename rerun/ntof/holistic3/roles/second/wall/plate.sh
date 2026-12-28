#!/bin/bash
cd /media/ucla/work/ntof_pass2/holistic3/second; for m in front noout; do export MECH=/tmp/second_g4/run/mech_$m.csv; for x in "board 7.7" "board 6.1" "cap 7.7" "near 7.7" "front 7.7" "plate_out 7.7" "cap 6.1"; do set -- $x; VOLN=Src_$1 wall/roomsrc.sh M_${m}_$1_$2 wl_vtx3.csv 61 400000 --gamma-lines $2:1; done; done
