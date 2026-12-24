import pandas as pd, numpy as np
g=pd.read_parquet('g4_tracklike.parquet'); BIT=dict(D=1,B=2,A=4,C=8); MW,MP=.4751e6,3.3494e6
g['acc']=(g.tu.abs()<.5)&(g.tv.abs()<.5)
g['own']=[(t&BIT[a])!=0 for t,a in zip(g.trig_arms,g.armL)]
g['k']=g.file.astype(str)+'_'+g.event.astype(str)
t=g[(g.trig_arms!=0)]
print('own-arm fired | track, by arm'); print(t[t.acc].groupby('armL').own.mean())
print('cap of tracks',t[t.acc].cap.value_counts(normalize=True).round(3).to_dict())
print('op of tracks',t[t.acc].op.value_counts(normalize=True).round(3).to_dict()); print('ov',t[t.acc].ov.value_counts(normalize=True).head(8).round(3).to_dict())
# threshold scan, lepton-own deposits; all four arms pooled
for wt in (.5,):
  for pt in (.5,.7,.9,1.1,1.3,1.5):
    f=g[(g.wall_eV>=wt*MW)&(g.plas_eV>=pt*MP)][['k','armL']].drop_duplicates()
    s=g[g.acc&g.k.isin(f.k)]; n=s.groupby(['k','armL']).size(); r2=(n>=2).mean(); e=(n>=2).sum()**.5/len(n)
    kk=set(f.k+f.armL); own=(s.k+s.armL).isin(kk).mean()
    m=s.groupby('k').armL.nunique(); cross=(m>=2).sum()
    opp=s.groupby('k').armL.agg(lambda v:len(set(v)&{'A','C'})==2 or len(set(v)&{'B','D'})==2).sum()
    print(f'wall {wt} plastic {pt} MIP: arm-events {len(n)} r2 {100*r2:.2f}+-{100*e:.2f} %  own-arm {own:.3f}  cross-arm events {cross} = {100*2*cross/len(n):.2f} % per arm-event (opp {opp})')
# identity of cross pairs
s=t[t.acc]; m=s.groupby('k').armL.nunique(); c=s[s.k.isin(m[m>=2].index)]
from collections import Counter
C=Counter()
for k,q in c.groupby('k'):
    x,y=q.iloc[0],q[q.armL!=q.armL.iloc[0]].iloc[0]
    adj={x.armL,y.armL} not in ({'A','C'},{'B','D'})
    kind='e+e- one gamma' if x.op=='conv' and y.op=='conv' and x.parent==y.parent else 'delta' if 'eIoni' in (x.op,y.op) else 'same gamma' if x.parent==y.parent else 'two gammas'
    if x.track==y.track: kind='SAME track crosses two'
    C[('adj' if adj else 'opp',kind)]+=1
print(C)
