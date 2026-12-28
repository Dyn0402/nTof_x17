"""late_slab.py -- late 12B pairs (>= 45 ms): plastic spectrum per arm against Geant4 with an extra aluminium sheet before the wall; outside 12B added as measured classes (share 15.4 % of hw triggers -> scale fixed at 0 g/cm2)"""
import os,sys,uproot,numpy as np,pandas as pd; sys.path.insert(0,'wall'); from sm import *
EB=np.array([2,2.5,3,3.6,4.4,5.2,6.4,7.2,8,10.]); D=pd.read_parquet('wall/wds.parquet',columns=['arm','t','E','Eo','hit','acc'],filters=[('t','>=',45)]); D=D[(D.E>0)&(D.E>=D.Eo)]; dat={a:np.histogram(D.E[D.arm==i],EB,weights=(D.hit-D.acc)[D.arm==i])[0] for i,a in enumerate('ABCD')}
SC_OUT=float(sys.argv[1]) if len(sys.argv)>1 else 8.5; W=dict(pl0=2.0652,liq0=3.3491,ves0=1.2942,wall0=.94874,cham0=.47058); out={a:0 for a in 'ABCD'}
for c,w in W.items():
    f=f'wall/sim/{c}_arms.parquet'
    if not os.path.exists(f): print('missing',c); continue
    d=pd.read_parquet(f); N=pd.read_csv(f'wall/sim/{c}_skim.csv').events[0]; E,h,_=sm(d[['pL','pR']].to_numpy(),d[['g0','g1','g2','g3']].to_numpy(),d.arm.to_numpy())
    for i,a in enumerate('DBAC'): out[a]=out[a]+np.histogram(E[h&(d.arm==i).to_numpy()],EB)[0]/N*w/100*SC_OUT
r0=None
for s in ('S_b12_0','S_b12_0.5','M_noout_b12','W_noout_b12','W_win_b12'):
    f=f'wall/sim/{s}_clu.root'
    if not os.path.exists(f): continue
    x=uproot.open(f)['clu'].arrays(['g','p','arm'],library='np'); N=int(open(f'wall/sim/{s}_n.txt').read()); E,h,_=sm(x['p'],x['g'],x['arm']); T=0; M=0; V=0; X2=0
    for i,a in enumerate('DBAC'):
        n=np.histogram(E[h&(x['arm']==i)],EB)[0]; m=n/N+out[a]; k=slice(1,9); v=(n/N**2)/m**2+1/np.maximum(dat[a],1)+.03**2; r=dat[a]/m; b=(r[k]/v[k]/r[k]**2).sum()/(1/v[k]/r[k]**2).sum(); X2+=(((r[k]/b-1)**2)/v[k]).sum(); T=T+dat[a]; M=M+m; V=V+n/N**2
    if r0 is None: r0=M
    print(f'{s:12s}: data/G4 shape',((T/M)/(T[1:9].sum()/M[1:9].sum())).round(3),' chi2 (4 arms x 8 bins - 4, 3 % syst.)',round(X2,1),' pairs >= 2.5 MeV per decay rel. to none %.3f'%(M[1:9].sum()/r0[1:9].sum()))
