"""evts.py -- coincidences wall group x plastic bar (yields' pair files) -> one row per arm trigger with bar, plastic mV, wall mV, time; signal and accidental windows. cache/ev_<run>.parquet, cache/bunches.csv"""
from lib import *; import pandas as pd, sys
CF={'none':[224345,224347,224349,224353],'B4C':[224450,224451,224452,224453,224454],'3Hew':[224456,224457,224462,224464,224467],'Pb':[224470,224473,224474],'3He2':[224490,224502,224510,224520],'prod':[224540,224548,224570,224622,224640,224651,224658,224672,224700,224706]}
if __name__=='__main__':
    os.makedirs('cache',exist_ok=True); BB=[]
    for c,rs in CF.items():
        for r in rs:
            try: P,dt,bl,q=prep(r)
            except Exception as e: print(r,repr(e)); continue
            if len(P)==0: print(r,'empty'); continue
            print(c,r,'bunches',len(bl),'Q',q.sum().round(1),'dt',np.round(dt,1),'tmax',P['t_us'].max()/1e3); BB.append(dict(cfg=c,run=r,nb=len(bl),Q=q.sum(),tmax=P['t_us'].max()/1e3)); O=[]
            for sh in(0,150):
                x=P[np.abs(P['dt']-np.array(dt)[P['arm']]-sh)<40]; x=x[x['w']>=.7*WT[x['arm']]]
                d=pd.DataFrame({k:x[k] for k in('bunch','t_us','arm','grp','bar','w','p')}).sort_values(['bunch','arm','t_us']); g=((d.bunch.diff()!=0)|(d.arm.diff()!=0)|(d.t_us.diff()>.2)).cumsum().to_numpy()
                d['g']=g; j=d.groupby('g'); m=d.loc[j.p.idxmax(),['bunch','t_us','arm','bar','p','g']].set_index('g'); m['w']=j.w.max(); m['wgrp']=d.loc[j.w.idxmax()].set_index('g').grp; m['sg']=1 if sh==0 else -1; O.append(m)
            pd.concat(O).to_parquet(f'cache/ev_{r}.parquet')
    pd.DataFrame(BB).to_csv('cache/bunches.csv',index=False)
