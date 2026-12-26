"""hvval.py -- track fraction P(gated track in arm | trig_arm, >= 25 ms) in 60 s bins of the wall clock, all production sub-runs -> cache/hvval.parquet. Uses triggers/ and tracks/cache (gated tracks of the present view)."""
import pandas as pd,numpy as np,glob,sys
O=[]; T={a:pd.read_parquet(f'/media/ucla/work/ntof_pass2/holistic/tracks/cache/trk_{a}.parquet',columns=['tag','ev','gated'],filters=[('gated','==',True),('ms','>',25)])[['tag','ev']].drop_duplicates() for a in 'ABCD'}
T={a:t.assign(k=1).set_index(['tag','ev']).k.index for a,t in T.items()}; print({a:len(t) for a,t in T.items()},flush=True); import gc
T2={a:pd.Series(1,index=t).groupby(level=0) for a,t in T.items()}; G={a:{k:v.index.get_level_values(1).to_numpy() for k,v in t} for a,t in T2.items()}
for f in sorted(glob.glob('triggers/*.parquet')):
    d=pd.read_parquet(f,columns=['run','subrun','tag','event_id','t_wall','t_since_flash_ns']+[f'trig_{a}' for a in 'ABCD']); d=d[d.t_since_flash_ns>=25e6]; d['m']=(d.t_wall//60).astype(int)
    for a in 'ABCD':
        q=d[d['trig_'+a]]; h=np.zeros(len(q),bool)
        for t,i in q.groupby('tag',observed=True).indices.items(): h[i]=np.isin(q.event_id.to_numpy()[i],G[a].get(t,[]))
        g=q.assign(h=h).groupby(['run','subrun','tag','m'],observed=True).h.agg(['size','sum']).reset_index(); g['arm']=a; O.append(g)
O=pd.concat(O,ignore_index=True)
for c in ('run','subrun','tag'): O[c]=O[c].astype(str)
O.to_parquet('cache/hvval.parquet'); print(len(O))
