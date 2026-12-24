import sys; sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17')
import pandas as pd, numpy as np
from sept26_prelim_analysis import pass1_tracks as P
c=['run','subrun','tag','event_id','bunch','arm','tanx','tany','p0_x','p0_y','x_local','y_local','x_p0','y_p0','x_t0','y_t0','gated','gated_precut','gated_reco','in_acceptance','angle_calibrated','t_since_flash_ns','arms_lit','n_coinc_arms','coinc_A','coinc_B','coinc_C','coinc_D','wall_A','wall_B','wall_C','wall_D','censored_window','t0_railed','d_faint','low_charge','d_hole','b_box','x_rescued','x_split_child','y_split_child','q_total','chi2dof_x','chi2dof_y','xy_time_ok','xy_balance_ok','is_flash','dca_source_mm']
s=set(P.campaign_schema().names); c=[k for k in c if k in s]
d=P.read(c); d=d[d.t_since_flash_ns.notna()&~d.run.isin(P.PRE_ACCESS_RUNS)]
d['ms']=d.t_since_flash_ns/1e6
d['ev']=pd.factorize(d.run+'/'+d.subrun+'/'+d.event_id.astype(str))[0]
for k in ('run','subrun','tag','arm','arms_lit'): d[k]=d[k].astype('category')
for k in d.select_dtypes('float64'): d[k]=d[k].astype('float32')
d['g']=d.gated.fillna(False).astype(bool)&(d.x_t0<=300)&(d.y_t0<=300)&(d.angle_calibrated.fillna(False).astype(bool)|(d.arm=='B'))
d.to_parquet('/media/ucla/work/ntof_pass2/pair5/team/control/tracks.parquet',index=False)
print(len(d),d.ev.nunique()); print(d.groupby('arm')[['gated','gated_precut','gated_reco','in_acceptance','g']].sum())
