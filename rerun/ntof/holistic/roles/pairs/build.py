"""build.py -- compact table of gated tracks (all arms, t >= 5 ms, or beam-off runs), one sub-run table at a time -> cache/trk.parquet; and trigger-time histogram -> cache/trig.parquet"""
import sys; sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17')
from sept26_prelim_analysis import pass1_tracks as P
import pandas as pd, numpy as np, pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
B=['gated','gated_uncensored','angle_calibrated','censored_window','low_charge','t0_railed','d_faint','d_hole','b_box','xy_time_ok','xy_balance_ok','x_quality_ok','y_quality_ok','x_slope_reliable','y_slope_reliable','x_split_child','y_split_child','x_rescued','y_rescued']+[f'{k}_{a}' for k in('coinc','wall','plastic') for a in 'ABCD']+['no_stage1_class']
F=['x_local','y_local','tanx','tany','chi2dof_x','chi2dof_y','q_total','x_q_u50','y_q_u50','x_t0','y_t0','target_x_mm','target_y_mm','target_z_mm','dca_source_mm','dtc_ns','amp_norm','p0_x','p0_y','p0_z','d_x','d_y','d_z','pred_sipm_bar','pred_sipm_s_mm','x_t0_err','y_t0_err','x_n_sig5','y_n_sig5','drift_len_mm','x_q_sum','y_q_sum']
I=['x_n_strips','y_n_strips','track_id','x_ftst','event_id','bunch','n_coinc_arms']; S=['run','subrun','tag','arm','pred_plastic']
cos=set(P.cosmic_tags()); w=None; n=0
sch=pa.schema([(c,pa.string()) for c in S]+[(c,pa.int64()) for c in I]+[(c,pa.bool_()) for c in B]+[(c,pa.float32()) for c in F]+[('t_since_flash_ns',pa.float64()),('cosmic',pa.bool_())])
w=pq.ParquetWriter('/media/ucla/work/ntof_pass2/holistic/pairs/cache/trk.parquet',sch,compression='zstd')
for k,f in enumerate(P.files()):
    have=pq.read_schema(f).names; t=pq.read_table(f,columns=[c for c in sch.names if c in have])
    m=pc.or_(pc.fill_null(t['gated'],False),pc.fill_null(t['gated_uncensored'],False))
    d=t.filter(m).to_pandas(); d['cosmic']=d.tag.isin(cos); d=d[d.cosmic|(d.t_since_flash_ns>=5e6)] if 't_since_flash_ns' in d else d[d.cosmic]
    for c in sch.names:
        if c not in d: d[c]=None
    for c in B: d[c]=d[c].astype('boolean').fillna(False).astype(bool)
    for c in F+['t_since_flash_ns']: d[c]=pd.to_numeric(d[c],errors='coerce').astype('float64')
    for c in I: d[c]=pd.to_numeric(d[c],errors='coerce').astype('float64').fillna(-1).astype('int64')
    for c in S: d[c]=d[c].where(d[c].isna(),d[c].astype(str))
    w.write_table(pa.Table.from_pandas(d[sch.names],schema=sch,preserve_index=False)); n+=len(d)
    if k%100==0: print(k,n,flush=True)
w.close(); print('rows',n)
