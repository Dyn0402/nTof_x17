cd /media/ucla/work/ntof_pass2/holistic3/roomcheck; P=/home/dylan/PycharmProjects/nTof_x17/.venv/bin/python
$P mkchanges.py; cp changes_roomcheck.json model/changes/roomcheck.json; cd model
EAR2_PHOTOS=../ph $P build.py --no-photos --out /tmp/rc.html 2>&1 | tail -4
PYTHONPATH=/tmp/rcpkgs timeout 600 $P check_model.py --day 2026-07-20 > ../check_new_0720.txt 2>&1; cd ..; diff check_base_0720.txt check_new_0720.txt | cut -c1-330
$P - <<'F'
import json
a=json.load(open('parts_before.json')); b={x['id']:x for x in json.load(open('model/out/parts_all.json'))}
import csv; w=csv.writer(open('mass_change.csv','w')); w.writerow('id material kg_before kg_after'.split()); T={}
for i in sorted(set(a)|set(b)):
    x,y=a.get(i),b.get(i)
    if x!=y:
        ka,kb=(x or {}).get('kg',0) or 0,(y or {}).get('kg',0) or 0; m=(y or x)['material']; w.writerow([i,m,round(ka,2),round(kb,2)]); print(i,m,round(ka,1),round(kb,1)); T[m]=T.get(m,0)+kb-ka
print(T)
F
