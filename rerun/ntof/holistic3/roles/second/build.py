"""build.py -- compact A/C track table from stage3_r5, read file by file: late beam (25-76 ms, runs >= 84) and beam-off (registry class cosmic).  One row per gated, angle-calibrated track -> trk_beam.parquet, trk_off.parquet"""
import glob,re,sys,numpy as np,pandas as pd,pyarrow.parquet as pq
from sept26_prelim_analysis import pass1_tracks as p1
S='/media/ucla/work/ntof_pass2/holistic3/second/'
C='run subrun tag event_id arm track_id x_local y_local tanx tany q_total x_t0 y_t0 t_since_flash_ns gated angle_calibrated point_like corner_fake f_min low_charge trig_this_arm trig_A trig_B trig_C trig_D wall_A wall_B wall_C wall_D wall_mv_this_arm plastic_mv_this_arm t_arr_ns drift_len_mm path_len_mm x_split_child y_split_child x_rescued y_rescued x_n_strips y_n_strips x_n_sig5 y_n_sig5 q_rel ln_gain pred_sipm_s_mm dca_source_mm x_chi2_ex y_chi2_ex bunch v_t hv_ok x_ftst'.split()
ct=set(p1.cosmic_tags()); B=[];O=[]
for f in p1.files():
    n=int(re.search(r'run_(\d+)',f.name).group(1)); have=set(pq.read_schema(f).names); c=[x for x in C if x in have]
    d=pq.read_table(f,columns=c,filters=[('arm','in',['A','C']),('gated','=',True)]).to_pandas()
    if not len(d): continue
    d['nrun']=n; off=d.tag.isin(ct); d['ms']=d.t_since_flash_ns/1e6 if 't_since_flash_ns' in d else np.nan
    O.append(d[off]); 
    if n>=84: B.append(d[~off&d.ms.between(25,76)])
for k,v in (('beam',B),('off',O)):
    d=pd.concat([x for x in v if len(x)],ignore_index=True); d.to_parquet(S+f'trk_{k}.parquet'); print(k,len(d),d.arm.value_counts().to_dict(),'runs',d.nrun.nunique()); print(d.isna().mean()[lambda x:x>0].round(3).to_dict())
