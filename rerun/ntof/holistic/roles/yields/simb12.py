import glob,pandas as pd,numpy as np
from lib import *
for tag in('b12m','b12d','lib','capm'):
    fs=sorted(glob.glob(f'../calo/sim/{tag}_*.parquet'))
    if not fs: continue
    d=pd.concat([pd.read_parquet(f) for f in fs]); d['w']=d[['g0','g1','g2','g3']].max(axis=1); d['p']=d[['pL','pR']].max(axis=1); ns=sum(pd.read_parquet(f,columns=['nsim']).nsim.iloc[0] for f in fs); print(tag,len(fs),'nsim',ns,'weight',d.weight.describe()[['min','max']].tolist())
    for ew,ep in((.2375,1.67),(.285,2.4),(.285,2.8),(.285,3.2)):
        q=d[(d.w>=ew)&(d.p>=ep)]; print('  ',ew,ep,'arm-triggers per primary',f'{q.weight.sum()/ns:.5g}','per arm 0-3',[round(q.weight[q.arm==a].sum()/ns*1e4,4) for a in range(4)],'n',len(q))
