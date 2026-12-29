"""t5: per named volume: hard counts of G4 per element, captures, efficiency; top cable / electronics / plastics volumes."""
from lib import *; import json
for s in('npn','nph','b4n'):
    x=dict(np.load(H3+f'ref3/room2/full_{s}.npz',allow_pickle=True)); nm=x['names']; C=json.load(open(H3+f'ref3/room2/cap_{s}.json')); cv=defaultdict(float); mat={}
    for k,n in C.items(): r,z,v,m=k.split('|'); cv[v,int(z)]+=n; mat[v]=m
    q=(x['kind']==1)&(x['e']>3)&(x['e']<7); hv=defaultdict(float); so=defaultdict(float)
    np.add.at(H:=np.zeros((len(nm),100)),(x['nm'][q],x['Z'][q]),x['w'][q]); q2=(x['kind']==1)&(x['e']>1)&(x['e']<1.75); np.add.at(S:=np.zeros((len(nm),100)),(x['nm'][q2],x['Z'][q2]),x['w'][q2])
    print('==',s,'materials hard:'); mm=defaultdict(float); ms=defaultdict(float); mc=defaultdict(float)
    for i,v in enumerate(nm):
        for z in np.flatnonzero(H[i]+S[i]): mm[mat.get(v,'?'),z]+=H[i,z]; ms[mat.get(v,'?'),z]+=S[i,z]
    for (v,z),n in cv.items(): mc[mat[v],z]+=n
    print([(k,round(v),'soft',round(ms[k]),'capt',round(mc[k])) for k,v in sorted(mm.items(),key=lambda u:-u[1])[:22]])
    for k in ('cable','elec','plastic'):
        print(k,'captures',{z:round(n) for (m,z),n in mc.items() if k in m.lower()})
        L=[(round(H[i].sum(),1),nm[i],{int(z):round(cv[nm[i],z]) for z in range(100) if cv.get((nm[i],z),0)>20}) for i in range(len(nm)) if k in mat.get(nm[i],'').lower()]; print('   ',sorted(L,key=lambda u:-u[0])[:8])
