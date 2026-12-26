# slab_gas.sh -- the gas slab with 15 x the statistics (2 processes) -> slab_gas.csv
source /media/ucla/work/ntof_pass2/holistic2/geant/env.sh; echo "material,mm,E_MeV,mode,n,made,expected,ratio,err,by_secondaries,leaving,cpu_s" > $S/pixe/slab_gas.csv
printf "k ArIso 27.7 6 300000\nfull ArIso 27.7 6 300000\n" | xargs -P 2 -L 1 /tmp/geant_build/pixe_slab 2>/dev/null | grep -a RESULT | sed 's/.*RESULT //' >> $S/pixe/slab_gas.csv
