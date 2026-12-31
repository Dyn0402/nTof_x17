"""ext.py -- el.parquet: single gated-or-not A C D tracks, own trigger, t > 8 ms, beam runs; mu.parquet: every A, C track in the clean beam-off sub-runs"""
import pandas as pd,numpy as np
from multiprocessing import Pool
import pyarrow.parquet as pq
from sept26_prelim_analysis import pass1_tracks as p1
c=pd.read_csv('/home/dylan/PycharmProjects/nTof_x17/ntof_cosmics/results/cosmic_subruns.csv')
off=set((f'run_{r}',s) for r,s in c[(c.clean_beam_off)&(c.at_prod_hv)&(c.run>=81)][['run','subrun']].itertuples(index=False))
cos=set((f'run_{r}',s) for r,s in c[['run','subrun']].itertuples(index=False))
C='run subrun event_id arm x_local y_local tanx tany tanx_nomap tany_nomap p0_x p0_y p0_z d_x d_y d_z gated q_per_len q_rel x_n_strips y_n_strips x_tan_err x_p0_err x_t0_err x_w x_t0 x_ftst chi2dof_x x_chi2_ex n_cand_x x_cens_frac x_n_flagged x_isochronous x_slope_reliable x_rescued x_q_u50 x_q_u90 x_q_uend x_q_sum y_q_sum drift_len_mm t_since_flash_ns t_wall trig_this_arm plastic_mv_this_arm pred_plastic dtc_ns intensity_e10 low_charge point_like corner_fake v_t hv_ok n_cand_y'.split()
def f(p):
    s=pq.read_schema(p).names; d=pd.read_parquet(p,columns=[k for k in C if k in s])
    if not len(d): return None
    k=(str(d.run.iloc[0]),str(d.subrun.iloc[0])); d['nev']=d[d.gated.fillna(False).astype(bool)].groupby(['event_id','arm']).event_id.transform('size'); 
    if k in off: d=d[d.arm.isin(['A','C'])]; w='mu'
    elif k in cos: return None
    else: d=d[d.arm.isin(['A','C','D'])&d.gated.fillna(False).astype(bool)&(d.nev==1)&(d.t_since_flash_ns>8e6)&d.trig_this_arm.fillna(False).astype(bool)]; w='el'
    d=d.copy()
    for q in d.columns:
        if d[q].dtype=='float64' and q not in('t_wall','event_id'): d[q]=d[q].astype('float32')
    return w,d
if __name__=='__main__':
    R=[]
    with Pool(3) as P:
        for r in P.imap(f,p1.files(),chunksize=4):
            if r is not None: R.append(r)
    for n in('el','mu'):
        q=pd.concat([d for w,d in R if w==n],ignore_index=True)
        for k in('run','subrun','arm'): q[k]=q[k].astype('category')
        q.to_parquet(n+'.parquet'); print(n,len(q),q.arm.value_counts().to_dict())
