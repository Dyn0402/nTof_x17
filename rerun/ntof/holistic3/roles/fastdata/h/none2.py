"""none2.py -- no-target 12B part x (counts over the 12B counts of the capsule, production) per bar, with (a) my gains, (b) ref3's gains (none / prod of gains_c.csv, column H), all bars whose cut lies above the 50 mV of the event cache -> h/none2.csv"""
import sys; sys.path.insert(0,'.'); from ratio import *
P=load('prod'); N=load('none'); T=np.array([4,5,6,8,10,12,14,17,20.]); ex=np.exp(-T[:-1]/29.14)-np.exp(-T[1:]/29.14); NB=pd.read_csv('cache/bunches.csv').groupby('cfg').nb.sum(); Ec,ac=cos(); G=pd.read_csv('/media/ucla/work/ntof_pass2/holistic3/ref3/room2/gains_c.csv').pivot(index='bar',columns='per',values='H'); G3=G.none/G['prod']; G1=pd.read_csv('none.csv').groupby('bar').g.first(); rows=[]
for lab,GN in(('mine',G1),('ref3',G3)):
  for nm in (['A1','A2','C1','C2'] if lab=='mine' else ['A1','A2','B1','B2','C1','C2','D1']):
    a,b=ARM.index(nm[0]),int(nm[1]); s=lambda d:d[(d.arm==a)&(d.bar==b)&(d.w>=WT[a])]; p,n=s(P),s(N); g=GN[nm]
    for e in(3.3,4,5,6,7):
        mv=float(S.plastic_mV(e,nm))*g
        if mv<50: continue
        f=lambda d,g,w:np.histogram(d.t_us/1e3,T,weights=(d.sg if w else 1.)*(S.plastic_MeV(d.p/g,nm)[0]>=e))[0]; cb=((Ec>=e)&(ac==a)).sum()/2/LV*np.diff(T)
        z,vz=(f(n,g,1)-cb*NB['none'])/Q('none'),(f(n,g,0)+1)/Q('none')**2; h,vh=(f(p,1.,1)-cb*NB['prod'])/Q('prod'),(f(p,1.,0)+1)/Q('prod')**2; l=p[(p.t_us>4e4)&(p.t_us<7.8e4)]; A12=(l.sg*(S.plastic_MeV(l.p,nm)[0]>=e)).sum()/Q('prod')-((Ec>=e)&(ac==a)).sum()/2/LV*38*NB['prod']/Q('prod'); A12/=np.exp(-40/29.14)-np.exp(-78/29.14)
        M=np.stack([h-A12*ex,A12*ex],1); w=1/(vz+.02*vh); C=np.linalg.inv((M*w[:,None]).T@M); q=C@((M*w[:,None]).T@z); rows.append(dict(gains=lab,bar=nm,g=g,mV=mv,cut=e,x=q[1],ex=C[1,1]**.5,A12=A12))
R=pd.DataFrame(rows); R.to_csv('h/none2.csv',index=False); print(R[R.gains=='ref3'].round(3).to_string())
for lab,s in(('mine AC',R[R.gains=='mine']),('ref3 AC',R[(R.gains=='ref3')&R.bar.str[0].isin(['A','C'])]),('ref3 all usable',R[R.gains=='ref3'])):
    for e,g in s.groupby('cut'): w=1/g.ex**2; print(lab,e,'bars',len(g),'x %.3f +- %.3f chi2 %.1f'%((g.x*w).sum()/w.sum(),w.sum()**-.5,(((g.x-(g.x*w).sum()/w.sum())/g.ex)**2).sum()))
