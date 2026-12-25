"""pairs3.py -- pair |dt| fit with the prompt shape from beam-off COSMIC pairs (same reconstruction, same no-child cut); random part per single-track trigger vs time since flash -> pairs3.csv"""
from common import *; import pandas as pd,numpy as np
from scipy.optimize import minimize
rng=np.random.default_rng(3); E=np.r_[np.arange(0,601,40)]; P=pd.read_parquet('pairs_t.parquet'); K=pd.read_parquet('cos_t.parquet'); S=pd.read_parquet('feat_AC.parquet')
T=pd.read_parquet('trk_late.parquet',columns=['run','subrun','event_id','arm','track_id','t_since_flash_ns','low_charge']); T=T[(T.t_since_flash_ns>20e6)&T.arm.isin(['A','C'])&~T.low_charge.fillna(False).astype(bool)]; T=T.drop_duplicates(['run','subrun','event_id','arm']); T['ms']=T.t_since_flash_ns/1e6
def pairs(q,extra=[]):
    q=q.assign(ch=q.x_split_child.fillna(False).astype(bool)|q.y_split_child.fillna(False).astype(bool)).sort_values('track_id'); g=q.groupby([c for c in('run','subrun','tag','event_id')],observed=True); p=g.agg(k=('tb','size'),t1=('tb','first'),t2=('tb','last'),ch=('ch','any'),**{e:(e,'first') for e in extra}); p=p[(p.k==2)&~p.ch]; p['dt']=(p.t1-p.t2).abs(); return p
rows=[]
for a in('AC' if __name__=='__main__' else ''):
    c=pairs(K[(K.arm==a)&(K.n==2)]); h0=np.histogram(c.dt,E)[0].astype(float); p=pairs(P[P.arm==a],['t_since_flash_ns','tc']); p['ms']=p.t_since_flash_ns/1e6; w=S[(S.arm==a)&~S.intime]
    # random template: uniform arrival, seen through the estimator: flat over the fit range (measured arrival density of off-time tracks is flat 0..700 ns)
    H1=np.ones(15)/15; h0n=h0/h0.sum()
    for l,h in((20,25),(25,32),(32,42),(42,55),(55,75),(25,75)):
        s=p.ms.between(l,h); o=np.histogram(p.dt[s],E)[0]; N=T[(T.arm==a)&T.ms.between(l,h)].shape[0]
        def fit(o,H0):
            f=lambda v:(lambda m:(m-o*np.log(m)).sum())(np.maximum(v[0]*H0+v[1]*H1,1e-6)); return minimize(f,[o.sum()*.7,o.sum()*.3],bounds=[(0,None)]*2).x
        r=fit(o,h0n); b=[]
        for _ in range(100): hh=rng.poisson(h0); b.append(fit(rng.poisson(o),hh/hh.sum()))
        e=np.std(b,0); m=r[0]*h0n+r[1]*H1; chi=((o-m)**2/(m+(r[0]/h0.sum())**2*h0)).sum()
        rows.append(dict(arm=a,t_lo=l,t_hi=h,events=N,pairs=o.sum(),prompt=r[0],e_prompt=e[0],random=r[1],e_random=e[1],prompt_pct=100*r[0]/N,e_prompt_pct=100*e[0]/N,random_pct=100*r[1]/N,e_random_pct=100*e[1]/N,chi2=chi,ndf=13))
        if (l,h)==(25,75): np.savez(f'pairs3_{a}.npz',o=o,E=E,prompt=r[0]*h0n,random=r[1]*H1)
if __name__=='__main__': R=pd.DataFrame(rows); R.to_csv('pairs3.csv',index=False); pd.set_option('display.width',250); print(R.round(4).to_string())
