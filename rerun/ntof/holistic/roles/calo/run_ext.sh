cd /media/ucla/work/ntof_pass2/holistic/calo; P=/home/dylan/PycharmProjects/nTof_x17/.venv/bin/python
one(){ bash g4/run.sh $1 $2 $3 $4 $5; $P reduce_loc.py g4/$2_t0.root $6 $4 && rm -f g4/$2_t0.root; }
for i in 11 12 13 14 15 16; do one TB tb$i 200000 $i 7.63:1 gtb; one SD sd$i 200000 $i 7.63:1 gsd; one PL pl$i 40000 $i "" spl; one LS ls$i 40000 $i "" sls; one WALL wl$i 40000 $i "" swl; done
