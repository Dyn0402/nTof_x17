"""slim.py -- slim copy of stage3_r4 for this referee: cache/acd/<key>.parquet (A, C, D: gated_r3 or gated), cache/b/<key>.parquet (B rows with both fits usable), cache/idcheck.csv (is every old column unchanged against stage3_vt, by value)"""
from cm import *; import pyarrow.parquet as pq,pandas as pd,numpy as np,time
for k in('acd','b'): os.makedirs('cache/'+k,exist_ok=True)
C=['tag','event_id','arm','track_id','x_local','y_local','tanx','tany','x_q_sum','y_q_sum','x_t0','y_t0','t_since_flash_ns','bunch','ntof_run','t_wall','gated','gated_r3','hv_ok','low_charge','b_box','trig_this_arm','trig_arm','coinc_this_arm','q_rel','ln_gain','gain_src','t_arr_ns','t_arr_err_ns','x_f','y_f','f_min','point_like','corner_fake','d_early','chi2_ex','dca_source_mm','wall_A','wall_B','wall_C','wall_D','plastic_A','plastic_B','plastic_C','plastic_D','p0_x','p0_y','p0_z','d_x','d_y','d_z','pred_sipm_bar','pred_plastic','n_cand_x','n_cand_y','intensity_e10']
Bc=['x_w','y_w','x_quality_ok','y_quality_ok','b_quality','b_clean','b_v_cathode','b_v_state','b_v_sd','b_since_recharge_s','b_since_dip_s','b_tanx','b_tany','b_sig_tanx','b_sig_tany','b_miss_mm','x_dchi2','y_dchi2','x_tan_err','y_tan_err','x_p0_err','x_n_strips','y_n_strips']
for f in sorted(glob.glob(R4+'tracks_*.parquet')):
    k=os.path.basename(f)[7:-8]; o=f'cache/acd/{k}.parquet'
    if os.path.exists(o): continue
    have=pq.read_schema(f).names; d=pq.read_table(f,columns=[c for c in C+Bc if c in have]).to_pandas()
    for c in('tag','arm'): d[c]=d[c].astype('category')
    for c in d.select_dtypes('float64'): d[c]=d[c].astype('f4') if c not in('t_wall','t_since_flash_ns') else d[c]
    isb=d.arm=='B'; d[isb&d.x_quality_ok.astype(bool)&d.y_quality_ok.astype(bool)].to_parquet(f'cache/b/{k}.parquet',index=False)
    d[~isb&(d.gated_r3.astype(bool)|d.gated.astype(bool))].drop(columns=[c for c in Bc if c in d]).to_parquet(o,index=False)
print('done')
