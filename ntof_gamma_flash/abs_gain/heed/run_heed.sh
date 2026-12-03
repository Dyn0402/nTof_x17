#!/bin/bash
# run_heed.sh BUILD_DIR OUT_DIR -- Heed scan of cosmic-muon primary ionisation in Ar/iC4H10 90/10, 960 mbar, 295 K.
# Build: cmake -DCMAKE_PREFIX_PATH="$HOME/Software/garfield/install;$HOME/Software/root_6_40" <this dir>; make
B=$1; O=$2; mkdir -p "$O"
cd ~/Software/root_6_40 && source bin/thisroot.sh >/dev/null 2>&1
source ~/Software/garfield/install/share/Garfield/setupGarfield.sh
for p in 0.2 0.3 0.5 1 2 4 10 50; do
  for th in 0 30; do
    "$B"/heed_muon 28.4 $th 50000 "$O"/heed_p${p}_th${th} $p 960 295 7
  done
done
"$B"/heed_muon 28.4 0 50000 "$O"/heed_p4_th0_P1013_T293 4 1013.25 293.15 7
