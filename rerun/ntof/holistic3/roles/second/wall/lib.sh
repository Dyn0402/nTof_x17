#!/bin/bash
# lib.sh <0|1>: gamma library, 5 energies x 6 places, room's build
cd /media/ucla/work/ntof_pass2/holistic3/second; i=0
for e in 7.7 6.1 4.7 9.0 3.6; do for v in cap board front near plate_out plate_in; do i=$((i+1)); [ $((i%2)) = $1 ] || continue; t=L_${v}_$e; [ -e wall/sim/${t}_clu.root ] && continue; VOLN=Src_$v wall/roomsrc.sh $t wl_vtx3.csv $((3000+i)) 400000 --gamma-lines $e:1; done; done
