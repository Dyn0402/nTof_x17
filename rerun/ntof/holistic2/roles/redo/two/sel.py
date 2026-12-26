"""sel.py [part npart] -- events of stage3_r4 with good tracks in two or more chambers, 8-76 ms (beam) or beam off. -> cache/sel/<run>_<sub>.parquet (one row per track), and cache/n/<run>_<sub>.csv: number of events
with a good track in arm K and own trigger in arm X, per time window (denominators). Good: gated, not point_like, not corner_fake, not low_charge; D not d_early; run >= 84."""
import sys,os,glob,numpy as np,pandas as pd,pyarrow.parquet as pq; from pathlib import Path
V='/media/ucla/work/ntof_pass2/stage3_r4/'; os.makedirs('cache/sel',exist_ok=True); os.makedirs('cache/n',exist_ok=True)
C=['event_id','tag','arm','track_id','ntof_run','bunch','t_since_flash_ns','gated','point_like','corner_fake','low_charge','d_early','p0_x','p0_y','p0_z','d_x','d_y','d_z','x_local','y_local','tanx','tany','b_tanx','b_tany','b_quality','b_miss_mm','x_t0','y_t0','t_arr_ns','t_arr_err_ns','q_rel','q_total','trig_arm','trig_A','trig_B','trig_C','trig_D','pred_sipm_bar','dca_source_mm','angle_calibrated']
W=[8,12,18,26,40,76]; b=lambda s:s.astype('boolean').fillna(False).to_numpy(bool)
def one(f):
    n=Path(f).stem[7:]; run=int(n.split('_')[1])
    have=set(pq.read_schema(f).names); d=pd.read_parquet(f,columns=[c for c in C if c in have])
    for c in C:
        if c not in d: d[c]=np.nan
    d=d[b(d.gated)&~b(d.point_like)&~b(d.corner_fake)&~b(d.low_charge)&~b(d.d_early)&(b(d.angle_calibrated)|(d.arm=='B'))]
    ms=d.t_since_flash_ns.to_numpy(float)/1e6; off=(~np.isfinite(ms)).mean()>.999 if len(d) else True
    if not off: d=d[(ms>=8)&(ms<76)]
    d['ms']=d.t_since_flash_ns/1e6
    if not off:
        u=d.drop_duplicates(['event_id','arm']); w=pd.cut(u.ms,W,right=False,labels=False); t=u.trig_arm.fillna(-1).astype(int); q=pd.DataFrame(dict(w=w,arm=u.arm,trg=t)).value_counts().rename('n').reset_index(); q['run']=run; q.to_csv(f'cache/n/{n}.csv',index=False)
    g=d.groupby('event_id').arm.transform('nunique'); d=d[g>=2].drop(columns=['gated','point_like','corner_fake','low_charge','d_early','angle_calibrated','t_since_flash_ns']); d['cosmic']=off; d['run']=run; d['sub']=n.split('_',2)[2]; d.to_parquet(f'cache/sel/{n}.parquet',index=False); return n,off,len(d)
if __name__=='__main__':
    p,q=(int(x) for x in (sys.argv[1:3] or (0,1)))
    F=[f for f in sorted(glob.glob(V+'tracks_run_*.parquet')) if int(Path(f).stem.split('_')[2])>=84]
    for f in F[p::q]:
        if not os.path.exists('cache/sel/'+Path(f).stem[7:]+'.parquet'): print(*one(f),flush=True)
