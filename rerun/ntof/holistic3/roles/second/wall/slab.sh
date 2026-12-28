#!/bin/bash
cd /media/ucla/work/ntof_pass2/holistic3/second; export EXE=/tmp/second_room/build2/mx17_full_sim; P=-15.2,-35,-8.1,-0.020,0.111
if [ $1 = 0 ]; then for s in 1.0 0.5; do export SECOND_SLAB=$s; VOLN=Src_board wall/roomsrc.sh S_board_$s wl_vtx3.csv 41 400000 --gamma-lines 7.7:1; VOLN=Src_cap wall/roomsrc.sh S_cap_$s wl_vtx3.csv 42 400000 --gamma-lines 7.7:1; done; export SECOND_SLAB=0.5; VOLN=Src_board wall/roomsrc.sh S_board6_0.5 wl_vtx3.csv 43 400000 --gamma-lines 6.1:1
else unset SECOND_SLAB; POSE=$P wall/roomsrc.sh S_b12_0 b12_w09.csv 51 200000 --ion 5:12; for s in 0.5 0.25 1.0; do SECOND_SLAB=$s POSE=$P wall/roomsrc.sh S_b12_$s b12_w09.csv 51 200000 --ion 5:12; done; fi
