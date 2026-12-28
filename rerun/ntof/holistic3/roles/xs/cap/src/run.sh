#!/bin/bash
# run.sh <exe> <outdir> <n>: all elements, thermal, two processes
X=$1 O=$2 N=$3; mkdir -p $O; cd $O; for z in 1 5 6 7 8 9 11 12 13 14 16 17 18 19 20 22 24 25 26 28 29 30 48 50 82; do echo "$z 1 $z"; done > j.txt; echo "13 0 13hp" >> j.txt
xargs -P 2 -L 1 bash -c 'timeout 1500 '$X' $0 '$N' 0.0253 $1 z$2.csv > z$2.log 2>&1' < j.txt; ls z*.csv | wc -l; echo ALLDONE
