import csv
R=[r for r in csv.DictReader(open('/home/dylan/PycharmProjects/nTof_x17/ntof_processing/flash_pull/inputs/run_inventory_2026-10-20.csv'))]
import collections
k=[];seen=set()
def add(r,n):
    if r not in seen: seen.add(r); k.append((r,n))
inv={int(r['run']):(int(r['n_bunch'] or 0),int(r['n_beam_bunch'] or 0)) for r in R}
for r in (224640,224570,224672,224700): add(r,400)
for r in range(224451,224457): add(r,600)
beam=[r for r,(n,b) in inv.items() if 224345<=r<=224718 and (n>150 or r>=224688)]
off=[r for r in beam if inv[r][1]==0 and inv[r][0]>0]
for r in off[::4]: add(r,1500)
rest=[r for r in beam if r not in off]
for s in (0,4,2,6,1,3,5,7):
    for r in rest[s::8]: add(r,300)
    if s==4:
        for r in off: add(r,1500)
open('runlist.txt','w').write(''.join(f'{r} {n}\n' for r,n in k)); print(len(k),len(off),k[:30])
