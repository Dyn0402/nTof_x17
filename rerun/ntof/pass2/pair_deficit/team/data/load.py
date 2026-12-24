"""load.py -- compact table of every stage-3 view track row (all gates kept as columns), one sub-run at a time (bounded memory) -> trk_{AC,BD}.parquet"""
import os; os.environ.setdefault('WORK_DATA','/media/ucla/work'); os.environ.setdefault('X17_W_STRIP','35.1')
import sys; sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17')
from sept26_prelim_analysis import pass1_tracks as P
import pandas as pd, pyarrow as pa, pyarrow.parquet as pq
CAT=['run','subrun','tag','arm','event_class','arms_lit']
I=['event_id','track_id','bunch','ntof_run','x_n_strips','y_n_strips','n_cand_x','n_cand_y','x_rank','y_rank','n_coinc_arms','is_flash','pred_sipm_bar']
B=['gated','gated_reco','gated_uncensored','gated_precut','gated_nomap','in_acceptance','x_quality_ok','y_quality_ok','x_plausible','y_plausible','angle_calibrated']+[f'{k}_{a}' for k in('coinc','wall','plastic') for a in 'ABCD']+['censored_window','low_charge','xy_time_ok','xy_balance_ok','x_split_child','y_split_child','x_rescued','y_rescued']
F=['x_local','y_local','tanx','tany','chi2dof_x','chi2dof_y','q_total','q_per_len','x_q_sum','y_q_sum','x_t0','y_t0','x_ftst','y_ftst','target_x_mm','target_y_mm','target_z_mm','dca_source_mm','amp_norm','dtc_ns','p0_x','p0_y','p0_z','d_x','d_y','d_z']
cos=set(P.cosmic_tags())
sch=pa.schema([(c,pa.string()) for c in CAT]+[(c,pa.int64()) for c in I]+[(c,pa.bool_()) for c in B]+[(c,pa.float32()) for c in F]+[('t_since_flash_ns',pa.float64()),('cosmic',pa.bool_())])
W={k:pq.ParquetWriter(f'trk_{k}.parquet',sch) for k in('AC','BD')}
n=0
for f in P.files():
    have=pq.read_schema(f).names
    d=pq.read_table(f,columns=[c for c in sch.names if c in have]).to_pandas()
    for c in sch.names:
        if c not in d and c!='cosmic': d[c]=None
    d['cosmic']=d.tag.isin(cos)
    for c in B: d[c]=d[c].astype('boolean').fillna(False).astype(bool)
    for c in F+['t_since_flash_ns']: d[c]=pd.to_numeric(d[c],errors='coerce').astype('float64')
    for c in I: d[c]=pd.to_numeric(d[c],errors='coerce').astype('float64').fillna(-1).astype('int64')
    for c in CAT: d[c]=d[c].where(d[c].isna(),d[c].astype(str))
    for k in W: W[k].write_table(pa.Table.from_pandas(d.loc[d.arm.isin(list(k)),sch.names],schema=sch,preserve_index=False))
    n+=len(d)
for w in W.values(): w.close()
print('rows',n)
