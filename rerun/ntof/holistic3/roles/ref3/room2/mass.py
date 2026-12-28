"""mass.py -- mass in the model per region (room table kg column + mechanics file + chambers), captures per region and element (tallies, 1-20 ms), mean thermal-equivalent flux seen by aluminium"""
import json,csv,collections,sys; from build import region,REG
def tab(f):
    M=collections.defaultdict(lambda:collections.defaultdict(float)); P=[]
    for l in open(f):
        c=l.rstrip('\n').split('|')
        if len(c)<6 or l[0]=='#': continue
        try: kg=float(c[4])
        except ValueError: continue
        r=region(c[0],c[1]); M[r][c[2]]+=kg; P.append((r,c[0],c[2],kg))
    return M,P
M,Pt=tab('../../room/model/r3_0801_ins.txt')
for r in REG: print(r.ljust(8),{k:round(v,2) for k,v in sorted(M[r].items(),key=lambda q:-q[1])[:9]})
for s in('jn','b4h','w20'):
    C=json.load(open(f'cap_{s}.json')); T=collections.defaultdict(float); E=collections.defaultdict(float)
    for k,v in C.items(): r,z,n,m=k.split('|'); T[r,int(z)]+=v; E[r]+=v
    print(s,{r:dict(all=round(E[r]),H=round(T[r,1]),Al=round(T[r,13]),FeCrNi=round(T[r,26]+T[r,24]+T[r,28]),Cu=round(T[r,29]),Cl=round(T[r,17])) for r in REG})
print([p for p in Pt if p[1].startswith('wall_')][:12]); print('pmt parts',[(p[1],p[2],round(p[3],3)) for p in Pt if p[1].startswith('arm_plastic1') and p[1].endswith('_A')])
