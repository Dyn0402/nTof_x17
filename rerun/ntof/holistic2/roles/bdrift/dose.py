"""dose.py -- does the drift velocity fall with time or with protons since the recharge?  Tracks after HV dips > 3 V, split by the mean proton rate since the recharge."""
import numpy as np,pandas as pd
from v0 import fit
S=pd.read_csv('sparks.csv'); S=S[(S.run>=84)&(S.dip>3)]; st=S.t.to_numpy()
B=pd.read_parquet('cache/bunch.parquet').sort_values('t'); bt=B.t.to_numpy()+.5; cp=np.r_[0,np.cumsum(B.pi.to_numpy())]/1e13
d=pd.read_parquet('cache/v0.parquet'); d=d[(d.s>=0)&(d.s<900)&(d.x_local.abs()<130)]; i=np.searchsorted(st,d.t.to_numpy()+1.5,'right')-1
P=lambda t:cp[np.searchsorted(bt,t)]
d['P']=P(d.t.to_numpy())-P(st[i]); d['rate']=d.P/d.s.clip(1); print('rate quantiles [1e13 p/s]',d.rate.quantile([.05,.25,.5,.75,.95]).round(3).tolist())
q=d.rate.quantile([0,1/3,2/3,1]).to_numpy()
for key,edges in (('s',[5,15,30,45,60,90,120,180,240]),('P',[1,3,6,10,15,20,30,45,60,80])):
    print('against',key)
    for lo,hi in zip(edges[:-1],edges[1:]):
        o=[]
        for a,b in zip(q[:-1],q[1:]):
            g=d[(d[key]>=lo)&(d[key]<hi)&(d.rate>=a)&(d.rate<b)]
            if len(g)<150: o.append('   --        '); continue
            f=fit(g.x_local.to_numpy(float),g.x_w.to_numpy(float)*1000); o.append(f'{f[0]*239.1:5.1f}+-{f[3]*239.1:.2f} (<{key}> {g[key].mean():.0f})')
        print(f'{lo:4}-{hi:4}',' | '.join(o))
