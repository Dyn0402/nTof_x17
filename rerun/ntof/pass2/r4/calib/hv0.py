"""hv0.py -- drift and resistive channels of A-D from every hv_monitor.csv (543 sub-runs), one row per second -> cache/hv.parquet"""
import pandas as pd,numpy as np,os
H='/media/ucla/work/nTof_x17/gamma_flash/hvmon'; r=pd.read_csv('/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/ntof_registry.csv',low_memory=False)[['run','subrun','rclass','excluded']].drop_duplicates(['run','subrun'])
CH={'A':('9:0','5:1'),'B':('9:1','5:2'),'C':('9:2','5:3'),'D':('9:3','5:4')}; o=[]
for x in r.itertuples():
    d=pd.read_csv(f'{H}/run_{x.run}/{x.subrun}/hv_monitor.csv',low_memory=False); q=pd.DataFrame({'t':pd.to_datetime(d.timestamp)}); q['run']=np.int16(x.run); q['subrun']=x.subrun; q['prod']=x.rclass=='production'
    for a,(dr,rs) in CH.items():
        for k,c in (('dr',dr),('rs',rs)):
            for v in ('power','v0','vmon','imon'): q[f'{a}_{k}_{v}']=pd.to_numeric(d[f'{c} {v}'],errors='coerce').astype('f4')
    o.append(q)
D=pd.concat(o,ignore_index=True); D.to_parquet('cache/hv.parquet'); print(len(D),D.t.min(),D.t.max())
