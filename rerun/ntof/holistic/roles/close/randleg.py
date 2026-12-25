"""randleg.py -- compactness of the random tracks (late triggers of B or D, own arm of the chamber silent; pairs/r2/rand_tracks) -> randleg.parquet"""
from legs import *; from blob import legs as L_; import pandas as pd
r=pd.read_parquet(P+'holistic/pairs/r2/rand_tracks.parquet'); r=r[r.a.isin(['B','D'])].copy(); print(r.columns.tolist(),len(r))
for c in ('run','subrun','tag','arm'):
    if c in r: r[c]=r[c].astype(str)
js=[(*k,g.event_id.astype(int).tolist()) for k,g in r.groupby(['run','subrun','tag','arm'])]
with ProcessPoolExecutor(6) as ex: C_=pd.concat([x for x in ex.map(one,js,chunksize=16) if x is not None and len(x)])
w=L_(C_); w=r.merge(w[['tag','arm','event_id','track_id','f','x_tc','y_tc','q']],on=['tag','arm','event_id','track_id']); w.to_parquet(O+'randleg.parquet')
for a in 'AC':
    for l,m in (('|tb|<120',w.tb.abs()<120),('200-560',w.tb.between(200,560)),('all',w.tb>-1e9)): q=w[(w.arm==a)&m]; print(a,l,len(q),'f>=.8 %.3f f>=.85 %.3f >=.9 %.3f'%tuple((q.f>=t).mean() for t in (.8,.85,.9)))
