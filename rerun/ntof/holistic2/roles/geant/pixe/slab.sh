#!/bin/bash
# slab.sh -- all slab tests (2 processes) -> slab.csv
source ~/Software/geant4/install/bin/geant4.sh; D=/media/ucla/work/ntof_pass2/holistic2/geant; S=$D/g4/MX17_Full_Geant
g++ -O2 -std=c++17 -I$S/include -I$S/../MX17_Geant/shared $(geant4-config --cflags) -o /tmp/geant_build/pixe_slab $D/pixe/pixe_slab.cc $S/src/PhysicsList.cc $S/src/KXrayProcess.cc $S/src/AlCaptureCascade.cc $(geant4-config --libs) || exit 1
J=$(for m in k full off; do echo $m G4_Cu 0.009 6 400000; echo $m G4_Cu 0.0175 6 200000; echo $m G4_Cu 0.0175 3 200000; echo $m G4_Cu 1 6 4000; echo $m G4_STAINLESS-STEEL 0.023 6 200000; echo $m G4_Al 0.5 6 10000; echo $m ArIso 27.7 6 20000; echo $m ArIso 27.7 3 20000; echo $m G4_Cu 0.0175 0.1 100000; done)
echo "material,mm,E_MeV,mode,n,made,expected,ratio,err,by_secondaries,leaving,cpu_s" > $D/pixe/slab.csv
echo "$J" | xargs -P 2 -L 1 /tmp/geant_build/pixe_slab 2>/dev/null > /tmp/geant_build/slab.out; grep -a RESULT /tmp/geant_build/slab.out | sed 's/.*RESULT //' >> $D/pixe/slab.csv
