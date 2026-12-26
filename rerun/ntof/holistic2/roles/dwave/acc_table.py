"""acc_table.py -- cal/acc_blocked.csv: share of late tracks that would lie on working channels in both views, by chamber, pulse class and time since the flash"""
import numpy as np,pandas as pd,os
B=pd.read_parquet('/media/ucla/work/ntof_pass2/holistic/match/bunch_all.parquet',columns=['bunch','intensity_e10','run','subrun']); E=np.r_[1:30:1.,30,76]; out=[]
for arm,fs in (('A',['acc_b1A_run_145']),('C',['acc_b1C_run_145']),('D',['acc_b1_run_145','acc_b1_run_104'])):
    d=pd.concat([pd.read_parquet(f+'.parquet') for f in fs]); t=pd.concat([pd.read_parquet(f'/media/ucla/work/ntof_pass1/context_r2/trigtime/trigtime_{r}_{s}.parquet',columns=['eventId','bunch']).assign(run=r,sub=s) for r,s in d[['run','sub']].drop_duplicates().values]).drop_duplicates(['run','sub','eventId'])
    d=d.merge(t,left_on=['run','sub','e'],right_on=['run','sub','eventId'],how='left').merge(B.rename(columns=dict(subrun='sub')),on=['run','sub','bunch'],how='left'); d['cls']=np.where(d.intensity_e10>=600,'ded','par')
    for c,g in d.groupby('cls'):
        l=g[g.ms>35].acc; n0=l.mean()
        for lo,hi in zip(E[:-1],E[1:]):
            q=g[(g.ms>=lo)&(g.ms<hi)].acc/n0; out.append(dict(arm=arm,cls=c,lo=lo,hi=hi,ms=(lo+hi)/2 if hi<70 else 40,n=len(q),acc=min(q.mean(),1) if len(q)>=10 else np.nan,err=q.std()/np.sqrt(max(len(q),1))))
R=pd.DataFrame(out); R.to_csv('acc_blocked.csv',index=False); print(R[R.lo.isin([5,8,10,12,15,18,20,22,24,26])].pivot_table(index='lo',columns=['arm','cls'],values='acc').round(3))
