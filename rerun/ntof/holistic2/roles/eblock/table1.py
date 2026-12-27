"""table1.py -- first table: share of working channels per view, and share of late tracks lying on working channels of both views, per run, pulse class and time"""
import numpy as np,pandas as pd,os
from statelib import *; from donors import posmap,FE
E=np.r_[1:8:.5,8:12:1,12:32:2]; D=pd.read_parquet('donors.parquet'); rng=np.random.default_rng(0); GAP,EDGE=28.,.8
D=D[(D.tanx.abs()<.5)&(D.tany.abs()<.5)]
pre=lambda k: int(k.split('_')[1])<82
def cols(g,pm,p):
    t=g[p+'_tan_theta'].to_numpy(); a=g[p+'_p0'].to_numpy(); lo=np.minimum(a,a+t*GAP)-EDGE; hi=np.maximum(a,a+t*GAP)+EDGE; return (pm[None]>=lo[:,None])&(pm[None]<=hi[:,None])
O=[]
for arm in 'ACD':
    pm=posmap(arm); g=D[(D.arm==arm)].sample(3000,random_state=1); C={p:cols(g,pm[p],p) for p in 'xy'}
    for k in [k for k in keys() if 'run_161' not in k and 'run_76' not in k]:
        fs=[f'state/{k}_{f}.npz' for f in FE[arm]]
        if not all(map(os.path.exists,fs)): continue
        S=[load(f) for f in fs]; _,i,j=np.intersect1d(S[0]['ev'],S[1]['ev'],return_indices=True); ms=S[0]['ms'][i]; ok=S[0]['ok'][i]; cls=np.where(S[0]['I'][i]>=600,'ded','par')
        for c in ('ded','par'):
            for lo,hi in zip(E[:-1],E[1:]):
                m=np.flatnonzero(ok&(cls==c)&(ms>=lo)&(ms<hi)); m=rng.choice(m,min(len(m),150),replace=False)
                if len(m)<5: continue
                r=dict(arm=arm,key=k,run=int(k.split('_')[1]),cls=c,lo=lo,hi=hi,n=len(m)); acc={}
                for name in ('W','lo','hi'):
                    f={}
                    for p,s,ix in zip('xy',S,(i,j)):
                        w=s[name][ix][m]; live=~s['dead']; r[f'{name}_{p}']=w[:,live].mean(); col=C[p]&live[None]; n=col.sum(1); q=w.astype(np.float32)@col.T.astype(np.float32); f[p]=(q>=np.minimum(3,n))&(q>=.5*n); f[p+'all']=q>=n
                    v=(f['x']&f['y']).mean(1); r['acc_'+name]=v.mean(); r['acc_all_'+name]=(f['xall']&f['yall']).mean(); r['sd_'+name]=v.std()/np.sqrt(len(m))
                O.append(r)
T=pd.DataFrame(O); T.to_csv('table1_runs.csv',index=False)
A=T.groupby(['arm','cls','lo','hi']).agg(runs=('key','nunique'),n=('n','sum'),work_x=('W_x','mean'),work_y=('W_y','mean'),acc=('acc_W','mean'),acc_run_sd=('acc_W','std'),acc_lo=('acc_lo','mean'),acc_hi=('acc_hi','mean'),acc_all_strips=('acc_all_W','mean')).reset_index(); A.round(4).to_csv('table1.csv',index=False)
pd.set_option('display.width',250,'display.max_rows',300); print(A.pivot_table(index=['lo','hi'],columns=['arm','cls'],values=['acc','acc_run_sd']).round(2).to_string()); print(A.pivot_table(index=['lo','hi'],columns=['arm','cls'],values=['work_x','work_y']).round(2).to_string()); print(A.pivot_table(index=['lo','hi'],columns=['arm','cls'],values=['acc_lo','acc_hi']).round(2).to_string())
print(sorted(T.run.unique()))
