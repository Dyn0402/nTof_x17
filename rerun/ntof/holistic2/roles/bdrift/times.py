"""times.py -- cache/burst.parquet: absolute local time and protons of every joined DREAM burst; cosmic runs: linear event-number clock over the HV file of the sub-run. Then cache/ev.parquet: one row per trigger (beam) with B flags; cache/b.parquet: good B tracks with absolute time."""
import numpy as np,pandas as pd
r=pd.read_parquet('../../holistic/match/bursts.parquet'); r=r[r.bunch.notna()].copy(); r['ntof_run']=r.nt.astype(int); r['bunch']=r.bunch.astype(int)
X=pd.read_parquet('cache/bunch.parquet').drop_duplicates(['ntof_run','bunch']); r=r.merge(X,on=['ntof_run','bunch'],how='left')
r['run']=r.run.str[4:].astype(int); r['s']=r.ts*1e-8; r['off']=r.t-r.s; m=r.groupby(['run','subrun']).off.transform('median'); q=(r.off-m); print('clock scatter',q.quantile([.01,.1,.5,.9,.99]).round(2).tolist()); r['t']=r.s+m
r['g']=0; r=r.rename(columns=dict(subrun='sub'))[['run','sub','bunch','ntof_run','t','pi']].drop_duplicates(['run','sub','bunch']); r.to_parquet('cache/burst.parquet'); print(len(r),r.t.notna().mean())
r['k']=r.run.astype(str)+'/'+r['sub']+'/'+r.bunch.astype(str); M=r.set_index('k').t
key=lambda d:d.run.astype(str)+'/'+d['sub'].astype(str)+'/'+d.bunch.astype(str)
hv=pd.read_csv('hv_subruns.csv').set_index(['run','sub'])
d=pd.read_parquet('cache/trk_B.parquet',filters=[('x_quality_ok','==',True),('y_quality_ok','==',True),('run','>=',79)]); d['t']=key(d).map(M).to_numpy(); d['cos']=d['sub'].str.startswith('cos')
print('beam tracks timed',d.t[~d.cos].notna().mean())
# B gate: quality only; `gated` (column end inside the window for 42.6 um/ns) is wrong for B
nev=d[d.cos].groupby(['run','sub']).ev.agg(['min','max'])
for (a,b),q in d[d.cos].groupby(['run','sub']):
    if (a,b) in hv.index:
        h=hv.loc[(a,b)]; d.loc[q.index,'t']=h.t0+(q.ev-0)/max(nev.loc[(a,b),'max'],1)*(h.t1-h.t0)
d.to_parquet('cache/b.parquet'); print(len(d),d.t.notna().mean())
