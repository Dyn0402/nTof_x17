from common import *; import pandas as pd,numpy as np
R=[]
for run,sub in subruns():
    d=pd.read_parquet(f'flags2/{run}_{sub}.parquet',columns=['ntof_run','matched']+[f'{k}_{a}' for k in('wmv','pmv') for a in'ABCD']); d['none']=(d[[f'wmv_{a}' for a in'ABCD']].max(axis=1)==0)&(d[[f'pmv_{a}' for a in'ABCD']].max(axis=1)==0)
    for nt,q in d.groupby('ntof_run'): R.append((run,sub,nt,len(q),q.none.mean()))
R=pd.DataFrame(R,columns=['run','sub','nt','n','none']); x=R[R.none>.02]; print(len(R),len(x),x.none.describe(),x.n.sum()/R.n.sum()); print(x.head(20)); print(x.groupby('run').n.sum())
