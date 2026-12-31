import pandas as pd,glob,os
from multiprocessing import Pool
R=pd.read_csv('../scout9/cos_tags2.csv'); B='../../stage3_r5/tracks_'
C='run subrun tag event_id arm track_id p0_x p0_y p0_z d_x d_y d_z tanx tany tanx_nomap tany_nomap gated gated_precut gated_uncensored gated_reco in_acceptance x_quality_ok y_quality_ok x_n_strips y_n_strips x_n_cand n_cand_x n_cand_y q_total path_len_mm point_like corner_fake low_charge hv_ok acc_blocked wall_A wall_C trig_A trig_B trig_C trig_D coinc_A coinc_C plastic_A plastic_C x_isochronous y_isochronous x_slope_reliable y_slope_reliable x_plausible y_plausible chi2dof_x chi2dof_y f_min wall_mv_this_arm plastic_mv_this_arm t_wall x_rank y_rank t_arr_ns has_beam xy_time_ok xy_balance_ok drift_len_mm'.split()
R=R[R.clean]; fs=set(glob.glob(B+'*.parquet'))
allp={}
import pyarrow.parquet as pq
def f(p):
    n=pq.read_schema(p).names; t=pd.read_parquet(p,columns=[c for c in C if c in n]); t=t[t.arm.isin(['A','C'])]; k=t.tag.astype(str).isin(S); t=t[k]
    for c in t: 
        if t[c].dtype=='float64' and c!='t_wall': t[c]=t[c].astype('float32')
    return t
S=set(R.tag.astype(str)); runs=set(R.run.astype(str))
if __name__=='__main__':
    print(len(R),R.head(2).to_string()); q=[p for p in sorted(fs) if any(os.path.basename(p).startswith(f'tracks_run_{r}_') for r in runs)]
    with Pool(3) as P: L=[x for x in P.map(f,q,chunksize=4) if len(x)]
    d=pd.concat(L,ignore_index=True)
    for c in('run','subrun','tag','arm'): d[c]=d[c].astype('category')
    d.to_parquet('off.parquet'); print(len(d),d.tag.nunique(),d.groupby('arm').gated.agg(['size','sum']),d.run.value_counts()[lambda s:s>0].to_dict()); print(d.iloc[0].to_string())
