source /media/ucla/work/ntof_pass2/holistic2/geant/env.sh; cd $S/field
g++ -O2 -w -std=c++17 -I$G/include -I$G/../MX17_Geant/shared $(geant4-config --cflags) -o /tmp/geant_build/nscat nscat.cc $G/src/PhysicsList.cc $G/src/KXrayProcess.cc $G/src/AlCaptureCascade.cc $(geant4-config --libs) || exit 1
echo "target,E_MeV,elastic_mb,inelastic_mb,side_above13.6_mb,err,side_all_mb" > nscat.csv
for m in He3 C Al; do for e in 15 17 19.5 20.5 25 30 50; do echo $m $e 300000; done; done | xargs -P 1 -L 1 /tmp/geant_build/nscat > /tmp/geant_build/nscat.out 2>/dev/null
grep -a RESULT /tmp/geant_build/nscat.out | sed 's/.*RESULT //' >> nscat.csv
