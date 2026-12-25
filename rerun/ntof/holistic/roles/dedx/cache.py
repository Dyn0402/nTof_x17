"""cache.py -- slim per-track cache (A, C, D gated tracks; run class) from the pass-2 analysis view, one parquet: trk.parquet"""
import pandas as pd,numpy as np,csv,pyarrow.parquet as pq,pyarrow as pa
from sept26_prelim_analysis import pass1_tracks as p
C=['run','subrun','tag','event_id','arm','track_id','bunch','x_local','y_local','tanx','tany','gated','x_q_sum','y_q_sum','q_total','x_q_uend','y_q_uend','x_t0','y_t0','x_n_strips','y_n_strips','chi2dof_x','chi2dof_y','t_since_flash_ns','amp_norm','low_charge','b_box','d_hole','d_faint','censored_window','dca_source_mm','target_x_mm','target_y_mm','target_z_mm','p0_x','p0_y','p0_z','d_x','d_y','d_z','coinc_this_arm','n_coinc_arms','v_t','x_split_child','y_split_child','x_cens_frac','y_cens_frac','is_flash','x_isochronous','y_isochronous']
O='/media/ucla/work/ntof_pass2/holistic/dedx/trk.parquet'; cos=set(p.cosmic_tags()); W=None; n=0
import pyarrow.dataset as ds
for f in p.files():
    s=set(pq.read_schema(f).names); c=[x for x in C if x in s]
    d=pq.read_table(f,columns=c,filters=(ds.field('arm').isin(['A','C','D']))&(ds.field('gated')==True)).to_pandas()
    for x in C:
        if x not in d: d[x]=np.nan
    d['nt']=d.groupby(['tag','event_id','arm']).event_id.transform('size').astype('int16'); d['cosmic']=d.tag.isin(cos)
    for x in ('t_since_flash_ns','bunch'): d[x]=d[x].astype('float64')
    for x in ('coinc_this_arm','low_charge','b_box','d_hole','d_faint','censored_window','x_split_child','y_split_child','is_flash','x_isochronous','y_isochronous'): d[x]=d[x].astype('float32')
    for x in ('run','subrun','tag','arm'): d[x]=d[x].astype(str)
    for x in d.columns:
        if d[x].dtype=='float64' and x not in('t_since_flash_ns',): d[x]=d[x].astype('float32')
        if d[x].dtype.name in('Int64','Int32','boolean','Float64'): d[x]=d[x].astype('float32')
    d['event_id']=d.event_id.astype('int64'); t=pa.Table.from_pandas(d[C+['nt','cosmic']],preserve_index=False)
    if W is None: W=pq.ParquetWriter(O,t.schema)
    W.write_table(t.cast(W.schema)); n+=len(d)
W.close(); print(n)
