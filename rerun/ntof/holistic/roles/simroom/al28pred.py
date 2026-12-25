"""al28pred.py -- predicted singles per nominal pulse from 28Al: Al captures per part (alcap.csv) x counts per decay (sim/al28_*_singles.csv) at the data thresholds -> al28_pred.csv
sim arms 0=D 1=B 2=A 3=C.  Threshold in MeV per channel = mV x edge_MeV/T_mV (scint/edges_final.csv)."""
import numpy as np,pandas as pd
rng=np.random.default_rng(3); AR='DBAC'; TAU=194.5
Q=pd.read_csv('../scint/edges_final.csv').set_index(['kind','ch']); T=pd.read_csv('alcap.csv').set_index('vol')
J=[l.split()[:3] for l in open('al28jobs.txt')]
K={(k,a,c):Q.edge_MeV[('wall' if k=='w' else 'plastic',AR[a]+str(c+1))]/Q.T_mV[('wall' if k=='w' else 'plastic',AR[a]+str(c+1))] for k,n in(('w',4),('p',2)) for a in range(4) for c in range(n)}
def eff(tag,n,sw=1.,sp=1.):
    d=pd.read_csv(f'sim/al28_{tag}_singles.csv',names='e a k c E'.split()); s=np.where(d.k=='w',.08,.06); E=d.E*(1+s*rng.normal(size=len(d))/np.sqrt(d.E)); mv=E/np.array([K[x] for x in zip(d.k,d.a,d.c)]); w=(d.k=='w').values
    o={}
    for r,m in(('w15',w&(mv>=15*sw)),('w40',w&(mv>=40*sw)),('p50',~w&(mv>=50*sp))): o[r]=np.bincount(d.a[m],minlength=4)[[2,1,3,0]]/n    # order A B C D
    return o
def N(p): q=T[T.index.str.startswith(p)]; return q.room.sum(),q.roomhi.sum(),q.roomfast.sum(),(q.err**2).sum()**.5
def table(sw=1.,sp=1.):
    R=[]
    for t,p,n in J:
        if t=='cap2': continue
        th,ep,fa,er=N(p); e=eff(t,int(n),sw,sp); tot=th+ep+fa
        if t=='foil': e={k:np.full(4,.5*v.sum()/4) for k,v in e.items()}    # sampled in the bar (solid of the foil volume), one arm: a surface source has half of the betas outside
        R.append(dict(part=t,thermal=th,epi=ep,fast=fa,cap=tot,**{r:tot*e[r].sum() for r in e},**{'e_'+r:tot*(e[r].sum()/int(n))**.5 for r in e},**{r+A:tot*e[r][i] for r in e for i,A in enumerate('ABCD')}))
    return pd.DataFrame(R).set_index('part')
if __name__=='__main__':
    print({k:round(v*(15 if k[0]=='w' else 50),3) for k,v in K.items()},'MeV at 15 / 50 mV')
    a=table(); a.to_csv('al28_pred.csv'); print(a.iloc[:,:10].round(1).to_string()); S=a.sum(); C=['w15','w40','p50']
    print('TOTAL counts per pulse',S[C].round(0).to_dict(),' Hz',(S[C]/TAU).round(2).to_dict()); far=a.drop('cap')[C].sum(); print('capsule',a.loc['cap',C].round(0).to_dict(),'other parts',far.round(0).to_dict())
    print('per arm Hz',{r:(S[[r+x for x in 'ABCD']].values.astype(float)/TAU).round(2).tolist() for r in C})
    for sw,sp in((.85,.85),(1.15,1.15)): b=table(sw,sp).sum(); print('thresholds x',sw,(b[C]/S[C]).astype(float).round(3).to_dict())

