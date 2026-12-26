cd /media/ucla/work/ntof_pass2/holistic2/escale; V="--pair-vertex-lib $PWD/vtx.csv --pair-vertex-vol"; L=$PWD/g4/MX17_Full_Geant/data/geometry; POSE="--capsule-pose -12.2,-35,-5.7,-0.082,0.097"; B="--ion 5:12 --pair-vertex-lib $L/b12_cfrp_ear2.csv --pair-vertex-vol He3Cap_CFRP $POSE"; Y="0.898+1.836:93.7,1.836:5.6,2.734:0.7"; H="7.63:0.4,6.0:0.2,5.0:0.2,4.0:0.2,3.0:0.2"
cat > jobs.txt <<J
cs_Lb 400000 11 --gamma-lines 0.6617:1 $V SrcLb
y_Lb 400000 12 --gamma-lines $Y $V SrcLb
cs_Lf 400000 13 --gamma-lines 0.6617:1 $V SrcLf
y_Lf 400000 14 --gamma-lines $Y $V SrcLf
h_plas 1200000 15 --gamma-lines 2.223:1 $V In_plas
h_liq 600000 16 --gamma-lines 2.223:1 $V In_liq
b12_1 170000 21 $B
b12_2 170000 22 $B
h_board 600000 17 --gamma-lines 2.223:1 $V Src_board $POSE
h_near 800000 18 --gamma-lines 2.223:1 $V Src_near $POSE
b_cap 2500000 19 --gamma-lines 0.4776:1 $V Src_cap
hard_board 600000 20 --gamma-lines $H $V Src_board $POSE
hard_front 600000 23 --gamma-lines $H $V Src_front $POSE
hard_near 800000 24 --gamma-lines $H $V Src_near $POSE
b12_3 170000 25 $B
b12_4 170000 26 $B
J
xargs -P 2 -L 1 ./run.sh < jobs.txt > jobs.log 2>&1
