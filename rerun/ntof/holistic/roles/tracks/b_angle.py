"""b_angle.py -- can chamber B's angle be used just after a recharge?  Fit speed x_w against x_local for wall-confirmed late tracks: slope = v_eff/239.1 mm if the tracks come from the capsule."""
import numpy as np,pandas as pd,pyarrow.dataset as ds
from sept26_prelim_analysis import pass1_tracks as P
c='cache/b_w.parquet'
import os
if not os.path.exists(c):
    d=P.read(['run','tag','event_id','x_w','y_w','x_local','y_local','x_tan_theta','y_tan_theta','x_q_u90','q_total'],arms='B',filter=(ds.field('t_since_flash_ns')>=20e6)&ds.field('gated')&ds.field('wall_B')); d.to_parquet(c)
d=pd.read_parquet(c); d['tag']=d.tag.astype(str); E=pd.read_parquet('cache/b_time.parquet').drop_duplicates(['tag','ev']); d=d.merge(E[['tag','ev','since']],left_on=['tag','event_id'],right_on=['tag','ev']); d['m']=d.since/60
d=d[(d.x_local.abs()<110)&(d.y_local.abs()<110)]
def fit(x,w):
    a,b=np.polyfit(x,w,1); 
    for _ in range(12):
        r=w-a*x-b; s=1.4826*np.median(abs(r-np.median(r))); k=abs(r)<2*s; a,b=np.polyfit(x[k],w[k],1)
    r=w-a*x-b; s=1.4826*np.median(abs(r)); return a,b,s
for lo,hi in ((0,1),(1,2),(2,4),(4,8),(8,15),(15,30),(30,90)):
    g=d[(d.m>=lo)&(d.m<hi)]; o=[]
    for p in 'xy':
        a,b,s=fit(g[p+'_local'].to_numpy(float),g[p+'_w'].to_numpy(float)*1000); x=g[p+'_local'].to_numpy(float); r=np.corrcoef(x,g[p+'_w'])[0,1]; o.append(f'{p}: slope*239.1 = {a*239.1:7.2f} um/ns  sigma/|v| {s/abs(a*239.1):.3f}  corr {r:.2f}')
    print(f'{lo}-{hi} min n={len(g)}',' | '.join(o))
