"""b12mix.py -- 12B: capsule + bars + liquids with the atoms of room10/b12.csv (3He), against the falling (29 ms) part and the total of the late data -> b12mix.csv"""
import json; from check import *
a={'b12_[1-9]':(642.,300000),'b12bar_[1-9]':(8.6,60000),'b12liq_[1-9]':(14.4,60000)}
T=0;Y=0;V=0
for k,(n,N) in a.items():
    t,s,e,nf=direct(k,'prod'); w=n*t/N; T+=w; Y=Y+w*(M9@s); V=V+(w*(M9@e**2)**.5)**2; print(k,'files',nf,'tags per atom %.4f weight %.2f'%(t/N,w),dict(zip(SUM,(100*(M9@s)).round(2))))
J=json.load(open('late.json')); n0=J['tags']
for i,k in enumerate(SUM): print(k,'Geant4 mix %.2f+-%.2f'%(100*Y[i]/T,100*V[i]**.5/T), 'data falling part %s'%( '%.2f+-%.2f'%tuple(100*J[q][v]/n0['b12'] for v in('b12','eb')) if (q:=dict(zip(SUM,('P nb','P op','W nb','W op'))).get(k)) else '%.2f+-%.2f'%(100*sum(J[q]['b12'] for q in('P nb','P op','W nb','W op'))/n0['b12'],100*sum(J[q]['eb']**2 for q in('P nb','P op','W nb','W op'))**.5/n0['b12'])))
