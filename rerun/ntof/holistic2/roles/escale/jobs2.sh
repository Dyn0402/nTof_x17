cd /media/ucla/work/ntof_pass2/holistic2/escale; A="--ion 5:12 --pair-vertex-lib /media/ucla/work/ntof_pass2/holistic2/geant/b12/b12_cfrp_ear2_pose1226.csv --pair-vertex-vol He3Cap_CFRP --capsule-pose -15.2,-35,-8.1,-0.020,0.111"
for i in 1 2 3 4; do echo "r$i 170000 50$i $A"; done | xargs -P 2 -L 1 bash run2.sh > jobs2.log 2>&1
