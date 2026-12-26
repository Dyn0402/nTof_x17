#!/bin/bash
# run_field.sh <tag> <n neutrons> <seed> [K outside, K capsule]: 12C(n,p)12B points in every carbon volume from the EAR2 beam at 13.6-200 MeV, capsule at the measured pose, no hall
source /media/ucla/work/ntof_pass2/holistic2/geant/env.sh; cd $S/field
nice $EXE -t 1 -n $2 -o ./$1 -s $3 $GEO $POSE --beam-offset -6.2 -5.7 --neutron $G/data/Final_evaluated_flux_Phase4_EAR2.root $G/data/ear2_profile_july2021_L19.3.root --emin 1.36e7 --emax 2e8 --fast-field $G/data/geometry/sigma_c12np_talys.csv ${4:-100} ${5:-20} > $1.log 2>&1; rm -f $1_t0.root
