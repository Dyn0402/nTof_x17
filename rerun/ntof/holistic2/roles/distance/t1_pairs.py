"""Pairs of tracks in perpendicular chambers: count, matching. Ref arm R in {A,C,D}: its 3-D direction is used; other arm O gives a position."""
import numpy as np, pandas as pd
from ntof_tracking.reco import geometry as G
D='/media/ucla/work/ntof_pass2/holistic2/distance/'
d=pd.read_parquet(D+'cache/multi_cosmic.parquet')
print(d.groupby('arm')[['gated','gated_reco','x_quality_ok','tan_sane']].mean())
d=d[d.hv_ok.fillna(True).astype(bool)]
# global coordinates of strip point; axis: n outward
P0={a:G.W_HAT[a]*G.STRIP_DIST[a] for a in 'ABCD'}
rows=[]
key=['tag','event_id']
for r,o in ['AD','CD','AB','CB','DA','DC','AC','CA','DB']:
    R=d[(d.arm==r)&d.tany.notna()&d.tanx.notna()]; O=d[d.arm==o]
    m=R.merge(O,on=key,suffixes=('','_o')); rows.append((r+o,len(m),m.groupby(key).ngroups))
    m.to_parquet(D+f'cache/pair_{r}{o}.parquet')
print(rows)
