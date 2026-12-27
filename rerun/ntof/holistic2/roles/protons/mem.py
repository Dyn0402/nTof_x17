"""mem.py -- H1, H2: pick-up and silicon monitor per recorded proton against (a) the charge of earlier pulses i8 (as syst/prev.py), (b) pulse class and own intensity, (c) offset at zero. X17 runs 224540-224718 (and 224269-224539 separately). -> mem.csv, lin.csv"""
import pandas as pd,numpy as np
B=pd.read_parquet('bunch.parquet'); B=B[(B.run>=224269)&(B.run<=224718)].copy()
for w in('th','ep','ev','kev'): B[w]=B[[f'{w}{k}' for k in range(1,5)]].sum(axis=1)
B['N']=B.th+B.ep+B.ev; B['t']=B.ps/1e9; B=B[B.t>1e9].sort_values('t').reset_index(drop=True)
t=B.t.to_numpy(); I=B.PI.to_numpy(float).clip(0); s=np.zeros(len(B)); prev=np.full(len(B),np.nan)
for k in range(1,14): d=t[k:]-t[:-k]; s[k:]+=np.where((d>.5)&(d<15),I[:-k]*np.exp(-d/1.21),0)
B['i8']=s/np.maximum(I,1e9); B['dt']=np.r_[np.nan,np.diff(t)]; B['Q']=s
G=B[(B.PI>1e12)].copy(); G['pk']=G.area/G.PI; 
g=G.groupby('run'); G['pk']/=g.pk.transform('median'); r=g.N.sum()/g.PI.sum(); G=G[G.run.map(r).between(.97*r.median(),1.03*r.median())]; G['r']=G.run.map(r)
G['cl']=np.where(G.PI>6e12,'ded','par'); print(len(G),G.groupby('cl').size().to_dict(),'i8 q',G.groupby('cl').i8.describe().round(3).to_string())
def fit(q,y,e):
    X=np.c_[np.ones(len(q)),q.i8,q.cl=='ded']/e[:,None]; C=np.linalg.inv(X.T@X); p=C@X.T@(y/e); return p,C,((y/e-X@p)**2).sum()
O=[]
for per,Z in (('july 224269-539',G[G.run<224540]),('camp 224540-718',G[G.run>=224540]),('camp even',G[(G.run>=224540)&(G.run%2==0)]),('camp odd',G[(G.run>=224540)&(G.run%2==1)])):
    R=[]
    for c,q in Z.groupby('cl'):
        for lo,hi in((-1,.02),(.02,.1),(.1,.3),(.3,.6),(.6,1.5),(1.5,9)):
            z=q[(q.i8>lo)&(q.i8<=hi)]
            if len(z)<200: continue
            row=dict(per=per,cl=c,i8=z.i8.mean(),n=len(z)); 
            for w in('N','th','ep','ev'): rr=Z.groupby('run')[w].sum()/Z.groupby('run').PI.sum(); ex=(z.PI*z.run.map(rr)).sum(); row[w]=z[w].sum()/ex; row['e'+w]=z[w].sum()**.5/ex
            x=z.pk[(z.pk-1).abs()<.03]; row['pk']=x.mean(); row['epk']=x.std()/len(x)**.5; row['PI']=z.PI.mean(); R.append(row)
    R=pd.DataFrame(R); O.append(R)
    for w in('N','th','ep','ev','pk'):
        p,C,c2=fit(R,R[w].to_numpy(),R['e'+w].to_numpy()); sc=max(1,(c2/(len(R)-3))**.5); print(f'{per:18s}{w:3s} slope {100*p[1]/p[0]:+.3f} +- {100*C[1,1]**.5*sc:.3f} % per unit i8; ded-par at equal i8 {100*p[2]:+.3f} +- {100*C[2,2]**.5*sc:.3f} %; chi2 {c2:.1f}/{len(R)-3}')
O=pd.concat(O); O.to_csv('mem.csv',index=False); print(O[O.per=='camp 224540-718'].round(5).to_string())
# (c) offset at zero: per-bunch regression PKUP area = a + b PI and SILI N = a + b PI, inside runs; bins of PI
L=[]
Z=G[G.run>=224540]
for lo,hi in((1,3),(3,3.8),(3.8,4.0),(4.0,4.1),(4.1,4.2),(4.2,4.4),(4.4,6),(6,8),(8,8.3),(8.3,8.5),(8.5,8.7),(8.7,9.5)):
    z=Z[(Z.PI>lo*1e12)&(Z.PI<=hi*1e12)]
    if len(z)<50: continue
    ex=(z.PI*z.r).sum(); x=z.pk[(z.pk-1).abs()<.05]; L.append((lo,hi,len(z),z.PI.mean()/1e12,z.N.sum()/ex,z.N.sum()**.5/ex,x.mean(),x.std()/len(x)**.5,x.std()))
L=pd.DataFrame(L,columns='lo hi n PI sili e pk epk rmspk'.split()); L.to_csv('lin.csv',index=False); print(L.round(4).to_string())
pa=L[(L.PI>3)]; 
for n,e in(('sili','e'),('pk','epk')):   # ratio = b + a/PI
    X=np.c_[np.ones(len(pa)),1/pa.PI]/pa[e].to_numpy()[:,None]; C=np.linalg.inv(X.T@X); p=C@X.T@(pa[n]/pa[e]); c2=((pa[n]/pa[e]-X@p)**2).sum(); print(n,'offset equivalent %.4f +- %.4f e12 protons, chi2 %.1f/%d'%(p[1]/p[0],C[1,1]**.5,c2,len(pa)-2))
# data quality
A=B[B.run>=224540]; print('bunches',len(A),'PI<0',(A.PI<0).sum(),'PI=0',(A.PI==0).sum(),'|PI|<1e11',(A.PI.abs()<1e11).sum(),'1e11-1e12',((A.PI>1e11)&(A.PI<1e12)).sum(),'1e12-3e12',((A.PI>1e12)&(A.PI<3e12)).sum())
z=A[A.PI.abs()<1e11]; print('zero PI but pick-up area>5e4',(z.area>5e4).sum(),'zero PI but SILI>50',(z.N>50).sum()); w=A[(A.PI>1e12)]; w=w.assign(q=w.area/w.PI/w.groupby('run').area.transform('median')*w.groupby('run').PI.transform('median')); print('PI>1e12, pick-up off by >5 %',((w.q-1).abs()>.05).sum(),' SILI off by >30 % and >5 sigma',(((w.N/(w.PI*w.run.map(r))-1).abs()>.3)&((w.N-w.PI*w.run.map(r)).abs()>5*(w.PI*w.run.map(r))**.5)).sum())
