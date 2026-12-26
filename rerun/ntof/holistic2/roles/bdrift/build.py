"""build.py -- cache/trg.parquet (one row per beam trigger: absolute time, flags) and cache/trk.parquet (every B track, plus slim A/C), cache/bunch.parquet (all n_TOF bunches: absolute local time, protons)."""
import numpy as np,pandas as pd,glob,sys,csv,pyarrow.parquet as pq,pyarrow as pa
O='cache/'; D='/media/ucla/work/ntof_pass1/context_r2/'; V='/media/ucla/work/ntof_pass2/stage3_vt/'
X=pd.read_parquet('/media/ucla/work/ntof_pass2/holistic/match/ntof_index.parquet')
if len(sys.argv)<2 or sys.argv[1]=='bunch':
    d=X.Date.astype('int64')%1000000; t=X.Time.astype('int64')
    dt=pd.to_datetime(dict(year=2000+d//10000,month=d//100%100,day=d%100,hour=t//10000,minute=t//100%100,second=t%100),errors='coerce')
    X['t']=dt.astype('datetime64[ns]').astype('int64')/1e9; X=X[['ntof_run','BunchNumber','PulseIntensity','t']].rename(columns=dict(BunchNumber='bunch',PulseIntensity='pi')); X.to_parquet(O+'bunch.parquet'); print(X.describe(),X.head())
X=pd.read_parquet(O+'bunch.parquet').set_index(['ntof_run','bunch']).t
if len(sys.argv)<2 or sys.argv[1]=='trg':
    w=None
    for f in sorted(glob.glob(D+'stage1/candidates_*.parquet')):
        s=f.split('candidates_')[1]; c=['eventId','ntof_run','bunch','is_flash','matched','B_strips']+[f'{k}_{a}' for k in('coinc','wall','plastic') for a in 'ABCD']+['tag']
        have=pq.read_schema(f).names
        if 'bunch' not in have or 'ntof_run' not in have: continue
        d=pq.read_table(f,columns=[k for k in c if k in have]).to_pandas(); d=d[d.bunch.notna()]
        if not len(d): continue
        d['t']=X.reindex(pd.MultiIndex.from_arrays([d.ntof_run.astype(int),d.bunch.astype(int)])).to_numpy()
        try: q=pd.read_parquet(D+f'trigtime/trigtime_{s}',columns=['eventId','t_dream_ns']).drop_duplicates('eventId').set_index('eventId').t_dream_ns; d['ms']=(d.eventId.map(q)/1e6).astype('float32')
        except FileNotFoundError: d['ms']=np.float32(np.nan)
        p=s[:-8].split('_'); d['run']=np.int16(p[1]); d['sub']='_'.join(p[2:]); d['tag']=d.tag.astype(str); d['eventId']=d.eventId.astype('int32'); d['ntof_run']=d.ntof_run.astype('int32'); d['bunch']=d.bunch.astype('int32')
        for k in c[3:5]+c[6:-1]: d[k]=d[k].astype('boolean').fillna(False).astype(bool) if k in d else False
        T=pa.Table.from_pandas(d[['run','sub','tag','eventId','ntof_run','bunch','t','ms','is_flash','matched','B_strips']+c[6:-1]],preserve_index=False)
        if w is None: w=pq.ParquetWriter(O+'trg.parquet',T.schema)
        w.write_table(T.cast(w.schema))
    w.close()
if len(sys.argv)<2 or sys.argv[1]=='trk':
    W={}
    F0=['tag','event_id','arm','track_id','x_local','y_local','x_p0','y_p0','x_w','y_w','x_tan_err','y_tan_err','x_t0','y_t0','x_t0_err','y_t0_err','x_q_sum','y_q_sum','x_q_u50','y_q_u50','x_q_u90','y_q_u90','x_q_uend','y_q_uend','chi2dof_x','chi2dof_y','x_dchi2','y_dchi2','t_since_flash_ns','bunch','ntof_run','tanx','tany','x_p0_err','y_p0_err']
    I0=['x_n_strips','y_n_strips','x_n_seed','y_n_seed','x_n_candidates','y_n_candidates']
    B0=['gated','x_quality_ok','y_quality_ok','x_slope_reliable','y_slope_reliable','censored_window','xy_time_ok','xy_balance_ok','x_isochronous','y_isochronous','wall_A','wall_B','wall_C','wall_D','plastic_B','coinc_A','coinc_B','coinc_C','coinc_D','x_split_child','y_split_child','low_charge']
    for f in sorted(glob.glob(V+'tracks_*.parquet')):
        have=pq.read_schema(f).names; d=pq.read_table(f,columns=[k for k in F0+I0+B0 if k in have]).to_pandas(); d=d[(d.arm=='B')|((d.arm!='B')&d.gated.fillna(False).astype(bool))]
        p=f.split('tracks_')[1][:-8].split('_'); o=pd.DataFrame(dict(run=np.full(len(d),int(p[1]),'int16'),sub='_'.join(p[2:]),tag=d.tag.astype(str).to_numpy(),ev=d.event_id.astype('int32').to_numpy(),ti=d.track_id.astype('int16').to_numpy(),arm=d.arm.astype(str).to_numpy())); o['ms']=(d.t_since_flash_ns/1e6).astype('float32').to_numpy() if 't_since_flash_ns' in d else np.float32(np.nan)
        for k in ('bunch','ntof_run'): o[k]=d[k].fillna(-1).astype('int32').to_numpy() if k in d else -1
        for k in F0[4:]:
            if k in('t_since_flash_ns','bunch','ntof_run'): continue
            o[k]=d[k].astype('float32').to_numpy() if k in d else np.float32(np.nan)
        for k in I0: o[k]=d[k].fillna(-1).clip(-1,32000).astype('int16').to_numpy() if k in d else np.int16(-1)
        for k in B0: o[k]=d[k].astype('boolean').fillna(False).astype(bool).to_numpy() if k in d else False
        o['t']=X.reindex(pd.MultiIndex.from_arrays([o.ntof_run,o.bunch])).to_numpy()
        for a,q in o.groupby('arm'):
            T=pa.Table.from_pandas(q.drop(columns='arm'),preserve_index=False)
            if a not in W: W[a]=pq.ParquetWriter(O+f'trk_{a}.parquet',T.schema)
            W[a].write_table(T.cast(W[a].schema))
    for w in W.values(): w.close()
