"""cache.py -- slim copies of the beam data for this folder, one file per sub-run.  run: cache.py PART NPART
cache/t/<run>_<sub>.parquet  one row per trigger with 1 <= t < 76 ms (flash excluded, bunch with beam): time, class, trig arms, wall group / plastic bar and their times (match/flags3)
cache/k/<run>_<sub>.parquet  tracks of A, C, D (gated or gated_precut), 1-76 ms
key ev = event_id (unique in a sub-run)."""
import sys,glob,os,numpy as np,pandas as pd,pyarrow.parquet as pq
R='/media/ucla/work/ntof_pass2/'
TC=['event_id','t_since_flash_ns','intensity_e10','is_flash','in_bunch','has_beam','bunch','ntof_run','tag','t_wall','has_flags','no_mm_hit']+[f'trig_{a}' for a in 'ABCD']
FC=['eventId']+[f'{k}_{a}' for a in 'ACD' for k in ('wmv','tw','wg','pmv','tp','pb')]
KB=['gated','gated_precut','gated_uncensored','low_charge','censored_window','xy_time_ok','xy_balance_ok','t0_railed','point_like','hv_ok','x_split_child','y_split_child','trig_this_arm','corner_fake','in_acceptance','x_slope_reliable','y_slope_reliable']
KF=['x_local','y_local','tanx','tany','p0_x','p0_y','p0_z','d_x','d_y','d_z','q_rel','q_total','x_q_sum','y_q_sum','x_q_u50','y_q_u50','x_q_u90','y_q_u90','x_q_uend','y_q_uend','x_t0','y_t0','t_arr_ns','t_arr_err_ns','f_min','chi2dof_x','chi2dof_y','x_chi2_ex','y_chi2_ex','dca_source_mm','amp_norm','x_n_sig5','y_n_sig5','x_cens_frac','y_cens_frac','v_t','x_n_strips','y_n_strips','drift_t_end_ns','tan_raw_x_frozen','tan_raw_y_frozen','v_drift_um_ns']
if __name__=='__main__':
    p,n=map(int,sys.argv[1:3]); os.makedirs('cache/t',exist_ok=True); os.makedirs('cache/k',exist_ok=True)
    for i,f in enumerate(sorted(glob.glob(R+'triggers/triggers_run_*.parquet'))):
        s=os.path.basename(f)[9:-8]
        if i%n!=p or os.path.exists(f'cache/k/{s}.parquet'): continue
        t=pq.read_table(f,columns=TC).to_pandas(); ms=t.t_since_flash_ns/1e6; t=t[t.in_bunch&t.has_beam&(t.intensity_e10>50)&~t.is_flash&(ms>=1)&(ms<76)]
        o=pd.DataFrame(dict(ev=t.event_id.astype('int32'),ms=t.t_since_flash_ns/1e6,ded=t.intensity_e10>=600,inten=t.intensity_e10.astype('f4'),b=t.ntof_run.astype('int64')*100000+t.bunch,tag=t.tag.astype(str),tw_s=t.t_wall,flags=t.has_flags.astype(bool),nohit=t.no_mm_hit.astype(bool),**{f'trig_{a}':t[f'trig_{a}'].astype(bool) for a in 'ABCD'}))
        g=pq.read_table(R+f'holistic/match/flags3/{s}.parquet',columns=FC).to_pandas().rename(columns={'eventId':'ev'}); g['ev']=g.ev.astype('int32'); o=o.merge(g.drop_duplicates('ev'),on='ev',how='left')
        for c in o.columns:
            if c[:3] in ('wg_','pb_'): o[c]=o[c].fillna(-1).astype('int8')
        o.to_parquet(f'cache/t/{s}.parquet',index=False)
        k=pq.read_table(R+f'stage3_r4/tracks_{s}.parquet',columns=['arm','event_id','t_since_flash_ns','track_id','x_ftst','y_ftst']+KB+KF,filters=[('arm','in',['A','C','D'])]).to_pandas()
        for c in KB: k[c]=k[c].astype('boolean').fillna(False).astype(bool)
        k=k[k.gated|k.gated_precut]; k=k[k.event_id.isin(o.ev)]
        q=pd.DataFrame(dict(ev=k.event_id.astype('int32'),arm=k.arm.astype(str),ms=k.t_since_flash_ns/1e6,tid=k.track_id.astype('int16'),x_ftst=k.x_ftst.fillna(-1).astype('int8'),y_ftst=k.y_ftst.fillna(-1).astype('int8'),**{c:k[c] for c in KB},**{c:k[c].astype('f4') for c in KF})); q.to_parquet(f'cache/k/{s}.parquet',index=False)
        if i%20==p: print(i,s,len(o),len(q),flush=True)
