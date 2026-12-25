#!/bin/bash
# runn.sh <tag> <n> <seed> <E MeV>: thermal neutrons leaving the CFRP wrap isotropically (r = 11.8 mm, |y - 8| < 43 mm)
source ~/Software/geant4/install/bin/geant4.sh; export LD_LIBRARY_PATH=$HOME/Software/root_6_40/lib:$LD_LIBRARY_PATH; cd /media/ucla/work/ntof_pass2/holistic/pairs/g4; S=MX17_Full_Geant; O=/media/ucla/work/ntof_pass2/holistic/trigger/gsim
TRIGSRC=axis TRIGY=8 TRIGH=43 TRIGR=11.8 /tmp/trig_g4_build2/mx17_full_sim -t 1 -n $2 -o $O/$1 -s $3 -g ArIso9010 --single neutron $4 90 0 --mechanics $S/data/geometry/ntof_mechanics_g4.csv --drift-gaps 26.7,31.4,27.7,29.1 --gas-pressure-torr 720.8 > $O/$1.log 2>&1
