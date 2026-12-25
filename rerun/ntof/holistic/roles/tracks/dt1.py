"""dt1.py -- wall minus plastic time, in-arm, for near and far tracks and beam-off is not available.  Cache per track: dtwp, wall det, plastic det, amplitudes, liquid amplitude (any amp within 40 ns)."""
import glob,re,numpy as np,pandas as pd,pyarrow.parquet as pq,sys,csv
reg={r['tag']:(int(r['run']),r['subrun']) for r in csv.DictReader(open('/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/ntof_registry.csv'))}
T=pd.concat([pd.read_parquet(f'cache/far_{a}.parquet',columns=['run','tag','ev','ms','s','x_local','y_local','tanx','q_total','cosmic']).assign(arm=a) for a in 'ACD']); T=T[(~T.cosmic)&(T.ms>=25)&(T.run>=84)]
T=T[~T.duplicated(['tag','ev','arm'],keep=False)]; T['sub']=T.tag.map(lambda t:reg[t][1])
subs=T.groupby(['run','sub']).size().reset_index(); rng=np.random.default_rng(1); subs=subs.sample(110,random_state=1); out=[]
for _,r in subs.iterrows():
    f=f'/media/ucla/work/ntof_pass1/context_r2/slim/ntof_hits_run_{r.run}_{r["sub"]}.parquet' 
    d=pq.read_table(f,columns=['eventId','detn','dt_ns','amp','family','arm']).to_pandas(); d['arm']=d.arm.astype(str); d['family']=d.family.astype(str); d=d[(d.dt_ns.abs()<60)]
    t=T[(T.run==r.run)&(T['sub']==r['sub'])]; d=d[d.eventId.isin(t.ev)]
    q=d[d.family!='WAL'].sort_values('amp',ascending=False).drop_duplicates(['eventId','arm','family'])
    w=d[d.family=='WAL'].sort_values('amp',ascending=False).drop_duplicates(['eventId','arm'])
    fam=d.family.unique()
    m=t.merge(w.rename(columns={'eventId':'ev','detn':'wn','dt_ns':'wt','amp':'wa'})[['ev','arm','wn','wt','wa']],on=['ev','arm'])
    for F,n in (('PSS','p'),('LIQ','l')):
        k=q[q.family==F] if F in fam else q[q.family.str.startswith(F[:2])]
        m=m.merge(k.rename(columns={'eventId':'ev','detn':n+'n','dt_ns':n+'t','amp':n+'a'})[['ev','arm',n+'n',n+'t',n+'a']],on=['ev','arm'],how='left')
    out.append(m)
pd.concat(out).to_parquet('cache/dt1.parquet'); print(fam,len(pd.concat(out)))
