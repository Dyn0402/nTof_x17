#!/bin/bash
# win.sh <win|both|noout> : plate variants with a guard: a run is kept only if no plate was left out
cd /media/ucla/work/ntof_pass2/holistic3/second; R=/tmp/second_g4/run; m=$1; export MECH=$R/mech_$m.csv
chk(){ if grep -q "mechanics: plate.*left out" $R/$1.log; then echo "$1 INVALID plate left out"; rm -f wall/sim/$1_*; else grep -o "placed [0-9]* parts.*Al)" $R/$1.log; fi; }
if [ $m != noout ]; then for x in "board 7.7" "board 6.1" "cap 7.7" "near 7.7" "front 7.7" "cap 6.1"; do set -- $x; VOLN=Src_$1 bash wall/roomsrc.sh W_${m}_$1_$2 wl_vtx3.csv 61 400000 --gamma-lines $2:1; chk W_${m}_$1_$2; done; fi
VOLN= POSE=-15.2,-35,-8.1,-0.020,0.111 bash wall/roomsrc.sh W_${m}_b12 b12_w09.csv 51 200000 --ion 5:12; chk W_${m}_b12
