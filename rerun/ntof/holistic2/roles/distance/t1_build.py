"""Slim table of all tracks (gated or not) of beam-off sub-runs with events that have tracks in >= 2 arms."""
import sys, pandas as pd, numpy as np, pyarrow.parquet as pq
from concurrent.futures import ProcessPoolExecutor
from sept26_prelim_analysis import pass1_tracks as p1
OUT='/media/ucla/work/ntof_pass2/holistic2/distance/cache/'
C=['run','subrun','tag','event_id','arm','track_id','x_local','y_local','p0_x','p0_y','p0_z','tanx','tany','tanx_nomap','tany_nomap','gated','gated_reco','x_quality_ok','y_quality_ok',
 'x_plausible','y_plausible','tan_sane','x_n_strips','y_n_strips','x_q_sum','y_q_sum','x_t0','y_t0','x_p0_err','y_p0_err','x_tan_err','y_tan_err','x_slope_reliable','y_slope_reliable','chi2dof_x','chi2dof_y','drift_t_end_ns','x_q_uend','y_q_uend','low_charge','d_faint','d_hole','b_box','x_rank','y_rank','dtc_ns','xy_time_ok','xy_balance_ok','x_chi2_ex','y_chi2_ex','b_tanx','b_tany','b_quality','hv_ok','amp_norm','point_like','x_n_sig5','y_n_sig5']
tags=set(p1.cosmic_tags())
def one(f):
    d=pq.read_table(f,columns=C).to_pandas(); d=d[d.tag.isin(tags)]
    if not len(d): return None
    k=['tag','event_id']; n=d.groupby(k).arm.transform('nunique'); nev=d.groupby(k).ngroups
    return d[n>=2], (f.name,nev,len(d))
if __name__=='__main__':
    fs=p1.files(); 
    import csv
    reg={(r['run'],r.get('subrun')) for r in csv.DictReader(open('rerun/ntof/ntof_registry.csv')) if r['rclass']=='cosmic'}
    runs={str(r[0]).replace('run_','') for r in reg}
    fs=[f for f in fs if f.stem.split('_')[2] in runs]; print(len(fs))
    with ProcessPoolExecutor(4) as ex: R=[r for r in ex.map(one,fs) if r]
    d=pd.concat([r[0] for r in R],ignore_index=True); d.to_parquet(OUT+'multi_cosmic.parquet')
    m=pd.DataFrame([r[1] for r in R],columns=['f','nev','ntrk']); m.to_csv(OUT+'files.csv'); print(len(m),m.nev.sum(),m.ntrk.sum(),len(d))
