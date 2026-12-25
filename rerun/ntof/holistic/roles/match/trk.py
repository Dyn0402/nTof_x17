"""trk.py -- tracks (A, C, D; >= 12 ms) joined with the re-timed scintillator content -> trk_late.parquet"""
from common import *; import pandas as pd,numpy as np
WE=dict(A=26,B=35,C=38,D=37);PE=dict(A=112,B=136,C=151,D=130); R=[]
C=['tag','event_id','arm','track_id','gated','t_since_flash_ns','x_t0','y_t0','x_ftst','y_ftst','x_q_u50','y_q_u50','x_q_u90','y_q_u90','q_total','x_local','y_local','tanx','tany','dca_source_mm','low_charge','t0_railed','coinc_A','wall_A','plastic_A','coinc_C','coinc_D','pred_sipm_bar','x_split_child','y_split_child','x_rescued','y_rescued','is_flash','n_coinc_arms']
for run,sub in subruns():
    import pyarrow.parquet as pq
    f=f'/media/ucla/work/ntof_pass2/stage3_vt/tracks_{run}_{sub}.parquet'; have=pq.read_schema(f).names
    t=pd.read_parquet(f,columns=[c for c in C if c in have],filters=[('arm','in',['A','C','D']),('t_since_flash_ns','>',12e6),('gated','==',True)])
    k=pd.read_parquet(f'flags3/{run}_{sub}.parquet'); k=k[[c for c in k.columns if not c.startswith('c_')]].rename(columns={'arm':'trg_arm','eventId':'event_id'})
    t=t.merge(k,on='event_id',how='left',suffixes=('','_f')); t['run']=run;t['subrun']=sub
    for a in'ABCD': t['m_'+a]=(t['wmv_'+a]>.85*WE[a])&(t['pmv_'+a]>.85*PE[a])&((t['tp_'+a]-t['tw_'+a]).abs()<6)
    R.append(t)
R=pd.concat(R,ignore_index=True)
for c in ('run','subrun','tag','arm'): R[c]=R[c].astype('category')
for c in R.select_dtypes('float64'): R[c]=R[c].astype('float32') if c!='t_since_flash_ns' else R[c]
R.to_parquet('trk_late.parquet'); print(len(R),R.arm.value_counts(),R.t_ns.isna().sum())
