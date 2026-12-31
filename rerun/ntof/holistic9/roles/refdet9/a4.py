import pandas as pd,numpy as np
D=pd.read_parquet('cl/early_tracks.parquet'); D=D[D.ms>=8]; D['pl']=D.point_like.fillna(False).astype(bool); B=np.arange(-360,781,60); print(B.tolist())
for a in 'AC':
    for n,m in (('silent 8-14',~D.own&(D.ms<14)),('silent 14-25',~D.own&D.ms.between(14,25)),('silent >40',~D.own&(D.ms>40)),('own 8-14',D.own&(D.ms<14))):
        t=D[(D.arm==a)&m&~D.pl].t_arr_ns; print(a,n,np.histogram(t,B)[0].tolist(),'nan',t.isna().sum())
    g=D[(D.arm==a)&D.own&~D.pl]; n=g.groupby(['tag','event_id']).ms.transform('size'); p=g[n==2].sort_values(['tag','event_id']); t=p.t_arr_ns.to_numpy().reshape(-1,2); ms=p.ms.to_numpy()[::2]
    for lo,hi in ((8,10),(10,14),(40,76)): k=(ms>=lo)&(ms<hi); print(a,'|dt| of own pairs',lo,hi,np.histogram(abs(t[k,0]-t[k,1]),np.arange(0,781,60))[0].tolist())
