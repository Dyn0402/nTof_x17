"""roomP.py -- room's Geant4 singles and pairs with the measured resolution, against data; ratio of P per energy bin"""
import numpy as np,pandas as pd; from sm import *
EB=np.array([2,2.5,3,3.6,4.4,5.2,6.4,7.2,8]); c=pd.read_parquet('wall/clu2.parquet'); d=pd.read_csv('wall/edata.csv'); d=d[(d.arm<0)&(d.t0==1.2)&(d.t1==8)].iloc[:8]; print('data P   ',(d.p/d.s).round(3).tolist())
G=c[['g0','g1','g2','g3']].to_numpy(); pp=c[['p0','p1']].to_numpy(); A=c.arm.to_numpy(); w=c.w.to_numpy()
for nm,(E,h) in {'room smear':(c.E.to_numpy(),c.hit.to_numpy()),'measured':sm(pp,G,A)[:2],'measured, wall light x1.3':sm(pp,G,A,wscale=1.3)[:2]}.items():
    for s in('he','w20','b4','jn','no'):
        k=(c.cfg==s).to_numpy(); S=np.histogram(E[k],EB,weights=w[k])[0]; P=np.histogram(E[k&h],EB,weights=w[k&h])[0]; n=np.histogram(E[k&h],EB)[0]; print(f'{nm:26s} {s:4s} P',(P/S).round(3),'n',n,' 3-7.2: %.3f +- %.3f'%(P[2:7].sum()/S[2:7].sum(),P[2:7].sum()/S[2:7].sum()/n[2:7].sum()**.5))
print('data 3-7.2 %.3f'%(d.p[2:7].sum()/d.s[2:7].sum()))
