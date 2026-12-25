"""dt5.py -- both ends of the wall group: for every single late track in A/C/D: best group, time and amplitude of both ends, best plastic."""
import numpy as np,pandas as pd,pyarrow.parquet as pq,csv
reg={r['tag']:(int(r['run']),r['subrun']) for r in csv.DictReader(open('/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/ntof_registry.csv'))}
T=pd.concat([pd.read_parquet(f'cache/trk_{a}.parquet',columns=['run','tag','ev','ms','bunch','x_local','y_local','tanx','tany','cosmic'],filters=[('gated','==',True),('ms','>=',15),('cosmic','==',False)]).assign(arm=a) for a in 'AC'])
T=T[~T.duplicated(['tag','ev','arm'],keep=False)&(T.run>=84)]; T['sub']=T.tag.map(lambda t:reg[t][1])
M=pd.read_parquet('cache/thru.parquet',columns=['tag','ev','col','cosmic']); K=set(map(tuple,M[M.col&~M.cosmic][['tag','ev']].to_numpy())); T['thru']=[(a,b) in K for a,b in zip(T.tag,T.ev)]
T=T[T.thru|(np.random.default_rng(3).random(len(T))<.35)]; out=[]
for (r,s),t in T.groupby(['run','sub']):
    d=pq.read_table(f'/media/ucla/work/ntof_pass1/context_r2/slim/ntof_hits_run_{r}_{s}.parquet',columns=['eventId','detn','dt_ns','amp','family','arm']).to_pandas(); d=d[d.dt_ns.abs()<60]; d['arm']=d.arm.astype(str); d['family']=d.family.astype(str); d=d[d.eventId.isin(t.ev)&d.arm.isin(['A','C'])].rename(columns={'eventId':'ev'}).sort_values('amp',ascending=False)
    w=d[d.family=='WAL'].drop_duplicates(['ev','arm','detn']).copy(); w['g']=(w.detn-1)//2; o=w[w.detn%2==1]; e=w[w.detn%2==0]; q=o.merge(e,on=['ev','arm','g'],suffixes=('1','2')); q['aa']=q.amp1*q.amp2; q=q[(q.dt_ns1-q.dt_ns2).abs()<15].sort_values('aa',ascending=False).drop_duplicates(['ev','arm'])
    p=d[d.family=='PSS'].drop_duplicates(['ev','arm']).rename(columns={'detn':'pn','dt_ns':'pt','amp':'pa'})[['ev','arm','pn','pt','pa']]
    out.append(t.merge(q[['ev','arm','g','dt_ns1','dt_ns2','amp1','amp2']],on=['ev','arm']).merge(p,on=['ev','arm'],how='left'))
pd.concat(out).reset_index(drop=True).to_parquet('cache/dt5.parquet'); print(len(pd.concat(out)))
