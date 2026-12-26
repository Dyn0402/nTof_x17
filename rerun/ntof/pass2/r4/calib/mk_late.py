"""mk_late.py -- slim calibration sample: gated tracks of A, C, D (and B) >= 8 ms + beam-off, with the new trigger flags and the profile features -> cache/late/<key>.parquet"""
import pandas as pd,numpy as np,glob,os,sys,pyarrow.parquet as pq
C=['tag','event_id','arm','track_id','gated','x_local','y_local','tanx','tany','x_q_sum','y_q_sum','q_total','chi2dof_x','chi2dof_y','t_since_flash_ns','low_charge','b_box','dca_source_mm','x_split_child','y_split_child','x_n_strips','y_n_strips','coinc_this_arm','t0_railed']
os.makedirs('cache/late',exist_ok=True); p,q=int(sys.argv[1]),int(sys.argv[2])
for f in sorted(glob.glob('/media/ucla/work/ntof_pass2/stage3_vt/tracks_run_*.parquet'))[p::q]:
    k=os.path.basename(f)[7:-8]
    if os.path.exists(f'cache/late/{k}.parquet'): continue
    h=pq.read_schema(f).names; d=pd.read_parquet(f,columns=[c for c in C if c in h],filters=[('gated','==',True)]); d['tag']=d.tag.astype(str); d['arm']=d.arm.astype(str); t=f'triggers/triggers_{k}.parquet'; cos=not os.path.exists(t)
    if 't_since_flash_ns' not in d: d['t_since_flash_ns']=np.nan
    if not cos:
        T=pd.read_parquet(t,columns=['event_id','t_wall','has_flags','trig_arm','t_since_flash_ns']+[f'trig_{a}' for a in 'ABCD']).set_index('event_id').reindex(d.event_id); d['t_wall']=T.t_wall.to_numpy(); d['has_flags']=T.has_flags.fillna(False).to_numpy(bool); d['trig_arm']=T.trig_arm.fillna(-1).to_numpy('int8'); d['own']=False
        for a in 'ABCD': m=(d.arm==a).to_numpy(); d.loc[m,'own']=T[f'trig_{a}'].fillna(False).to_numpy(bool)[m]
        d['t_since_flash_ns']=d.t_since_flash_ns.fillna(pd.Series(T.t_since_flash_ns.to_numpy(),index=d.index)); d=d[d.t_since_flash_ns>=8e6]
    d['nt']=d.groupby(['tag','event_id','arm']).track_id.transform('size').astype('int8'); d['cos']=cos; d['key']=k
    F=pd.read_parquet(f'cache/feat/{k}.parquet').drop(columns=['x_q_sum','y_q_sum','x_t0','y_t0']+[]) if os.path.exists(f'cache/feat/{k}.parquet') else None
    if F is not None:
        G=pd.read_parquet(f'cache/feat/{k}.parquet',columns=['x_t0','y_t0']); F=F.join(G); F['tag']=F.tag.astype(str); F['arm']=F.arm.astype(str); d=d.merge(F,on=['tag','arm','event_id','track_id'],how='left')
    for c in d.columns:
        if d[c].dtype=='float64' and c not in('t_wall','t_since_flash_ns'): d[c]=d[c].astype('float32')
        elif d[c].dtype==object or str(d[c].dtype)=='str':
            if c in('tag','arm','key'): d[c]=d[c].astype('category')
            else: d[c]=d[c].fillna(False).astype(bool)
    d.to_parquet(f'cache/late/{k}.parquet',index=False)
print('done')
