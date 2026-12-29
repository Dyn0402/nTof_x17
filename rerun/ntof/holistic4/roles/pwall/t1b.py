"""t1b.py -- lone ends: which channel, amplitude, against pulses with both ends"""
import numpy as np,pandas as pd,scint_cal as SC
d=pd.concat([pd.read_parquet(f't1_{i}.parquet') for i in(0,1)]); d=d[(d.t>=45)&(d.t<78)&(d.E>=3)&(d.E<9)&(d.E>=d.Eo)].reset_index(drop=True)
A=d.arm.to_numpy(); ed=np.array([[SC.edge(f'W{a}{g+1}') for g in range(4)] for a in 'ABCD'])
m=np.stack([d[f'm{e}_0'].to_numpy() for e in range(1,9)],1).reshape(-1,4,2); both=(m>0).all(2); hb=both.any(1); one=((m>0).any(2)&~both); lone=~hb&one.any(1); print('no both, lone',lone.mean())
print(d.groupby('arm')[[f'o{e}' for e in range(1,9)]].median().round(1)); print(d.groupby('arm')[[f'o{e}' for e in range(1,9)]].std().round(1))
for a in range(4):
    for g in range(4):
        s=A==a; v=m[s][:,g]; b=both[s][:,g]; l0=(v[:,0]>0)&(v[:,1]==0)&lone[s]; l1=(v[:,1]>0)&(v[:,0]==0)&lone[s]
        print('ABCD'[a],g+1,'both',b.sum(),'median ends',np.median(v[b],0).round(1),'| lone end1',l0.sum(),np.percentile(v[l0,0],[10,50,90]).round(1) if l0.sum() else '','| lone end2',l1.sum(),np.percentile(v[l1,1],[10,50,90]).round(1) if l1.sum() else '', 'min both 1%',np.percentile(v[b],1,axis=0).round(1))
print('energy bands: lone share, both share'); 
for lo,hi in((3,3.6),(3.6,4.4),(4.4,5.5),(5.5,7),(7,9)): s=(d.E>=lo)&(d.E<hi); print(lo,hi,lone[s].mean().round(4),hb[s].mean().round(4))
