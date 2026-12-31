"""events to refit: every second track of the narrow sample (p2) + up to 6 single trigger tracks of the same acquisition and chamber -> ev.parquet, jobs.txt"""
import p2; from p2 import *; import re
q=s.copy(); q['arm']=q.arm2; q['kind']='second'; A=[q[['run','event_id','tag','arm','kind','off','good','x_p02','y_p02','ul2','uh2','tl2','th2','cl2','ch2','ms']].rename(columns=lambda c:c[:-1] if c[-1]=='2' and c!='arm2' else c)]
rg=np.random.default_rng(3)
for (r,t),g in q.groupby(['run','tag']):
    d=pd.read_parquet(f'../../stage3_r5/tracks_{r}.parquet',columns=['event_id','tag','arm','track_id','trig_this_arm','gated','point_like','corner_fake','low_charge','d_early','t_since_flash_ns','p0_x','p0_y','p0_z','d_x','d_y','d_z','x_p0','y_p0','q_rel'],filters=[('tag','==',t),('arm','in',g.arm.unique().tolist())])
    d=d[d.groupby(['event_id','arm']).track_id.transform('size')==1]; k=d.trig_this_arm.fillna(False).astype(bool)&d.gated.astype(bool)&~d.point_like.astype(bool)&~d.corner_fake.astype(bool)&~d.low_charge.astype(bool)&(d.t_since_flash_ns.astype(float)>26e6); d=d[k]
    if not len(d): continue
    z=slopes(d[['p0_x','p0_y','p0_z']].to_numpy(float),d[['d_x','d_y','d_z']].to_numpy(float),d.arm)
    for a,b in z.items(): d[a]=b
    d=d[(d.cl.abs()<.45)&(d.ch.abs()<.45)]; d=d.sample(frac=1,random_state=1).groupby('arm').head(6); d['run']=r; d['kind']='single'; d['ms']=d.t_since_flash_ns.astype(float)/1e6; m=pd.concat([(d.tl-d.cl).abs(),(d.th-d.ch).abs()],axis=1).max(axis=1); d['off']=m>.2; d['good']=m<.1; A.append(d[['run','event_id','tag','arm','kind','off','good','x_p0','y_p0','ul','uh','tl','th','cl','ch','ms']])
E=pd.concat(A,ignore_index=True); E.to_parquet('ev.parquet'); print(E.groupby(['kind','arm']).agg(n=('off','size'),off=('off','sum'),good=('good','sum')))
J=pd.read_csv('jobs0.txt',sep=' ',header=None,names=['run','sub','tag','arm','b','o']); J['run']='run_'+J.run.astype(str)+'_'+J['sub']; u=E[['run','tag','arm']].drop_duplicates().merge(J,on=['run','tag','arm'],how='left'); print(len(u),u.b.isna().sum())
reg=pd.read_csv('/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/ntof_registry.csv',low_memory=False).drop_duplicates(['tag','subrun','run']); reg['r']='run_'+reg.run.astype(str)+'_'+reg.subrun; u=u.merge(reg[['r','tag','lat_epoch','rclass','eos_dir']].rename(columns=dict(r='run')),on=['run','tag'],how='left'); u['b']=u.b.str[2:]; k=(u.arm=='D')&((u.lat_epoch=='unplaced')|((u.rclass=='production')&(u.lat_epoch=='L2'))); u.loc[k,'b']='D_E2_beam_L1'; print(u.b.value_counts()); u.to_csv('jobs.csv',index=False)
