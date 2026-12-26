"""pairs2.py -- events with a clean B track (out/b_tracks.parquet) and a gated track of another chamber, both within 40 mm of the capsule axis, by quality class; same-chamber pairs of two good B tracks; reference A-C, A-D, C-D -> pairs2.csv"""
import numpy as np,pandas as pd
b=pd.read_parquet('out/b_tracks.parquet',columns=['run','tag','event_id','ms','quality','clean','miss_mm','tanx','tany'],filters=[('ms','>=',12)]).rename(columns=dict(event_id='ev')); p=b[b.miss_mm.abs()<40]; W=dict(A=(5,239.6),C=(28,239.1),D=(20,239.1)); o={}
for a,(w,L) in W.items():
    d=pd.read_parquet(f'cache/trk_{a}.parquet',columns=['tag','ev','ms','x_local','tanx'],filters=[('ms','>=',12),('run','>=',79)]); o[a]=d[((d.x_local-w-L*d.tanx)/np.hypot(1,d.tanx)).abs()<40][['tag','ev','ms']].drop_duplicates(['tag','ev'])
R=[]
for nm,lo in (('>= 12 ms',12),('>= 25 ms',25)):
    for c in ('I','II','III','IV'):
        q=p[(p.quality==c)&(p.ms>=lo)]; k=q[q.clean][['tag','ev','ms']].drop_duplicates(['tag','ev']); r=dict(time=nm,quality=c,clean_pointing_events=len(k))
        for a in 'ACD': d=o[a] if a!='D' else o[a][o[a].ms>=26]; r['B'+a]=len(k.merge(d[['tag','ev']],on=['tag','ev']))
        z=q[(q.tanx.abs()<.5)&(q.tany.abs()<.5)].groupby(['tag','ev']).size(); r['two_B_tracks']=int((z>=2).sum()); R.append(r)
    f=lambda x,y,t=lo:len(o[x][o[x].ms>=t].merge(o[y][['tag','ev']],on=['tag','ev'])); R.append(dict(time=nm,quality='reference AC / AD / CD',BA=f('A','C'),BC=f('A','D',max(lo,26)),BD=f('C','D',max(lo,26))))
R=pd.DataFrame(R); print(R.to_string()); R.to_csv('pairs2.csv',index=False)
