"""flags1.py -- P(stage-1 flag of arm X | trigger matched to arm X), by beam-pulse type, on a few sub-runs per period"""
from common import *; import pandas as pd,numpy as np
S1='/media/ucla/work/ntof_pass1/context_r2/stage1'; bt=pd.read_parquet('bunch_all.parquet'); R=[]
for run,sub in subruns()[::12]:
    e=pd.concat([pd.read_parquet(f).assign(ntof_run=int(f.split('_')[-2])) for f in glob.glob(f'slimev/{run}_{sub}_2*_events.parquet')])
    s=pd.read_parquet(f'{S1}/candidates_{run}_{sub}.parquet',columns=['eventId']+[f'{k}_{a}' for k in('wall','plastic','coinc') for a in 'ABCD'])
    b=bt[(bt.run==run)&(bt.subrun==sub)][['ntof_run','bunch','intensity_e10']]
    d=e[e.is_flash==0].merge(s,on='eventId').merge(b,on=['ntof_run','bunch'])
    d['ded']=d.intensity_e10>600
    for i,a in enumerate('ABCD'):
        for ded in(0,1):
            q=d[(d.matched==1)&(d.arm==i)&(d.ded==ded)]
            R.append(dict(run=run,arm=a,ded=ded,n=len(q),wall=q['wall_'+a].astype(bool).sum(),pl=q['plastic_'+a].astype(bool).sum(),co=q['coinc_'+a].astype(bool).sum()))
    u=d[d.matched==0]; 
    for ded in(0,1):
        q=u[u.ded==ded]; C=q[['coinc_'+x for x in'ABCD']].astype(bool).any(axis=1);W=q[['wall_'+x for x in'ABCD']].astype(bool).any(axis=1);P=q[['plastic_'+x for x in'ABCD']].astype(bool).any(axis=1)
        R.append(dict(run=run,arm='unm',ded=ded,n=len(q),wall=W.sum(),pl=P.sum(),co=C.sum()))
R=pd.DataFrame(R); g=R.groupby(['arm','ded'])[['n','wall','pl','co']].sum(); 
for c in('wall','pl','co'): g[c]=g[c]/g.n
print(g.round(4))
R['f']=R.co/R.n; print(R[R.arm!='unm'].pivot_table(index='run',columns=['arm','ded'],values='f').round(3))
