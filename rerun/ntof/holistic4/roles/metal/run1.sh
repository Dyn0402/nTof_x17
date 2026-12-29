#!/bin/bash
# run1.sh <S1|S3> <n> <seed base> : the three targets, one after the other
D=/media/ucla/work/ntof_pass2/holistic4/metal; k=0; for p in 3He B4C none; do k=$((k+1)); t=$(echo $p | tr 'BCH' 'bch'); timeout 5400 $D/g4.sh $1_${p}_$3 $2 $(($3+k)) .001 2 $t $D/model/$1_$p.txt; done
