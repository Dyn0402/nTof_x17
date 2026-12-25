"""pairs2.py -- time difference of the two tracks: in-time template (mixed in-time singles), accidental template (one in time, one with the wall-measured arrival density), binned fit; by time since flash"""
from common import *; import pandas as pd,numpy as np
from scipy.optimize import minimize
rng=np.random.default_rng(3); P=pd.read_parquet('pairs_t.parquet'); S=pd.read_parquet('feat_AC.parquet'); E=np.arange(0,601,40); rows=[]
P['ch']=P.x_split_child.fillna(False).astype(bool)|P.y_split_child.fillna(False).astype(bool)
for a in'AC':
    z=np.load(f'est_{a}.npz'); F=list(z['F']); d=S[S.arm==a].copy(); I=d.intime.values
    for p in'XY':
        for f in[c for c in F if c[0]==p]: d[f]=d[f]-d[p+'ftst'].map(d[I].groupby(p+'ftst')[f].median()).astype(float)
    tb=np.clip(d[F].values-z['med'],-600,600)@z['w']; it=tb[I]-np.median(tb[I]); of=tb[~I]-np.median(tb[I])
    H0=np.histogram(np.abs(rng.choice(it,400000)-rng.choice(it,400000)),E)[0]/4e5; H1=np.histogram(np.abs(rng.choice(it,400000)-rng.choice(of,400000)),E)[0]/4e5
    q=P[P.arm==a]; q=q.assign(cc=q.groupby(['run','subrun','event_id'],observed=True).ch.transform('any')); g=q.sort_values('track_id').groupby(['run','subrun','event_id'],observed=True); n=g.tb.transform('size'); q=q[n==2]; g=q.sort_values('track_id').groupby(['run','subrun','event_id'],observed=True)
    p=g.agg(t1=('tb','first'),t2=('tb','last'),ms=('t_since_flash_ns','first'),cc=('cc','first'),x1=('x_local','first'),x2=('x_local','last'),y1=('y_local','first'),y2=('y_local','last')); p['ms']/=1e6; p['dt']=(p.t1-p.t2).abs()
    for lab,s in(('no child 20-25',~p.cc&(p.ms<25)),('no child 25-35',~p.cc&p.ms.between(25,35)),('no child 35-50',~p.cc&p.ms.between(35,50)),('no child 50-75',~p.cc&(p.ms>50)),('no child 25-75',~p.cc&(p.ms>25)),('child 25-75',p.cc&(p.ms>25))):
        o=np.histogram(p.dt[s],E)[0]; N=s.sum()
        def nll(v): m=np.maximum(v[0]*H0+v[1]*H1,1e-6); return (m-o*np.log(m)).sum()
        r=minimize(nll,[N*.8,N*.2],bounds=[(0,None)]*2); m=r.x[0]*H0+r.x[1]*H1; J=np.array([H0,H1]); cov=np.linalg.inv((J/np.maximum(m,1e-6))@J.T); chi=(((o-m)**2)/np.maximum(m,1)).sum()
        tot=r.x.sum(); rows.append(dict(arm=a,sample=lab,pairs=N,prompt=r.x[0],e_prompt=cov[0,0]**.5,random=r.x[1],e_random=cov[1,1]**.5,f_random=r.x[1]/tot,e_f=cov[1,1]**.5/tot,chi2=chi,ndf=len(o)-2))
        if lab=='no child 25-75': np.savez(f'pairfit_{a}.npz',o=o,m0=r.x[0]*H0,m1=r.x[1]*H1,E=E); print(a,o,m.round(0),'beyond range',(p.dt[s]>=600).sum())
R=pd.DataFrame(rows).round(3); R.to_csv('pairs_time.csv',index=False); print(R.to_string())
