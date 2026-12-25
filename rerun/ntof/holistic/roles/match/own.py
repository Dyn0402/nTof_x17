"""own.py -- mislock test: P(own-arm wall x plastic | late pointing track) in the event itself, against the trigger nearest in time since flash in the NEXT bunch"""
from common import *; import pandas as pd,numpy as np
WE=dict(A=26,B=35,C=38,D=37);PE=dict(A=112,B=136,C=151,D=130)
T=pd.read_parquet('trk_late.parquet',columns=['run','subrun','event_id','arm','t_since_flash_ns','m_A','m_C','dca_source_mm','ntof_run','bunch']); T=T[(T.t_since_flash_ns>25e6)&T.arm.isin(['A','C'])&(T.dca_source_mm<40)]; r=[]
for (run,sub),q in T.groupby(['run','subrun'],observed=True):
    k=pd.read_parquet(f'flags3/{run}_{sub}.parquet',columns=['eventId','ntof_run','bunch','t_ns']+[f'{x}_{a}' for x in('wmv','pmv','tw','tp') for a in'AC']); m={a:((k['wmv_'+a]>.85*WE[a])&(k['pmv_'+a]>.85*PE[a])&((k['tp_'+a]-k['tw_'+a]).abs()<6)).values for a in'AC'}
    key=k.ntof_run.values*1e4+k.bunch.values; K=key*1e9*1.0; o=np.lexsort((k.t_ns.values,key)); ks=(key-key.min())[o]*1e8+k.t_ns.values[o]
    want=(q.ntof_run.values*1e4+q.bunch.values+1-key.min())*1e8+q.t_since_flash_ns.values; j=np.clip(np.searchsorted(ks,want),0,len(ks)-1); ok=abs(ks[j]-want)<5e6
    for a in'AC':
        s=(q.arm==a).values; r.append((run,sub,a,s.sum(),q['m_'+a].values[s].sum(),(s&ok).sum(),m[a][o][j][s&ok].sum()))
R=pd.DataFrame(r,columns='run sub arm n own n2 nxt'.split()); R.to_csv('own.csv',index=False); g=R.groupby('arm')[['n','own','n2','nxt']].sum(); print(g.assign(f=g.own/g.n,fn=g.nxt/g.n2)); R['f']=R.own/R.n; print(R[R.n>100].groupby('arm').f.agg(['min','max','std']))
