"""closure.py -- acceptance() against the direct count of working strips (limit = half pick-up) in the 20 acquisitions, for late donor tracks. -> closure.csv, closure_mean.csv"""
import numpy as np,pandas as pd,os
from statelib import *; from donors import posmap,FE; from accept import Acceptance
E=np.r_[1:8:.5,8:12:1,12:32:2]; D=pd.read_parquet('donors.parquet'); D=D[(D.tanx.abs()<.5)&(D.tany.abs()<.5)]; rng=np.random.default_rng(1); GAP,EDGE=28.,.8; A=Acceptance(); O=[]
def cols(g,pm,p):
    t=g[p+'_tan_theta'].to_numpy(); a=g[p+'_p0'].to_numpy(); lo=np.minimum(a,a+t*GAP)-EDGE; hi=np.maximum(a,a+t*GAP)+EDGE; return (pm[None]>=lo[:,None])&(pm[None]<=hi[:,None])
if __name__=='__main__':
    for arm in 'ACD':
        pm=posmap(arm); g=D[D.arm==arm].sample(400,random_state=5)
        C={p:cols(g,pm[p],p) for p in 'xy'}
        for k in [k for k in keys() if 'run_161' not in k and 'run_76' not in k]:
            S=[load(f'state/{k}_{f}.npz') for f in FE[arm]]; _,i,j=np.intersect1d(S[0]['ev'],S[1]['ev'],return_indices=True); ms=S[0]['ms'][i]; ok=S[0]['ok'][i]; I=S[0]['I'][i]; run=int(k.split('_')[1])
            for c in ('ded','par'):
                for lo,hi in zip(E[:-1],E[1:]):
                    m=np.flatnonzero(ok&((I>=600)==(c=='ded'))&(ms>=lo)&(ms<hi)); m=rng.choice(m,min(len(m),100),replace=False)
                    if len(m)<8: continue
                    f={}
                    for p,s,ix in zip('xy',S,(i,j)):
                        w=s['w'][ix][m]>=np.maximum(.45*s['a'][ix][m][:,None]*s['med'],FL); col=C[p]&~s['dead'][None]; n=col.sum(1); q=w.astype(np.float32)@col.T.astype(np.float32); f[p]=(q>=np.minimum(3,n))&(q>=.5*n)&(n>0)
                    v=(f['x']&f['y']).mean(1); tt=ms[m][:12]; P=np.mean([A(arm,np.full(len(g),t),840. if c=='ded' else 405.,run,g.x_local.to_numpy(),g.y_local.to_numpy(),g.tanx.to_numpy(),g.tany.to_numpy(),error=len(tt)<0)[0].mean() for t in tt]); er=A(arm,np.full(len(g),(lo+hi)/2),840. if c=='ded' else 405.,run,g.x_local.to_numpy(),g.y_local.to_numpy(),g.tanx.to_numpy(),g.tany.to_numpy())[1].mean()
                    O.append(dict(arm=arm,key=k,run=run,cls=c,lo=lo,hi=hi,n=len(m),direct=v.mean(),direct_err=v.std()/np.sqrt(len(m)),model=P,model_err=er))
        print(arm,flush=True)
    T=pd.DataFrame(O); T.to_csv('closure.csv',index=False); T['d']=T.model-T.direct
    G=T.groupby(['arm','cls','lo','hi']).agg(direct=('direct','mean'),run_sd=('direct','std'),model=('model','mean'),diff=('d','mean'),diff_sd=('d','std'),model_err=('model_err','mean')).reset_index(); G.round(4).to_csv('closure_mean.csv',index=False); print(G.round(3).to_string())
