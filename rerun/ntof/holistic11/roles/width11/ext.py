"""ext.py -- el.parquet: single gated A C D tracks, own trigger, t > 3 ms, beam runs; mu.parquet: gated single A, C tracks of the clean beam-off sub-runs (one A and one C track), from the stage3_r5 view"""
import pandas as pd,numpy as np
from multiprocessing import Pool
import pyarrow.parquet as pq
from sept26_prelim_analysis import pass1_tracks as p1
c=pd.read_csv('/home/dylan/PycharmProjects/nTof_x17/ntof_cosmics/results/cosmic_subruns.csv')
off=set((f'run_{r}',s) for r,s in c[(c.clean_beam_off)&(c.at_prod_hv)&(c.run>=81)][['run','subrun']].itertuples(index=False))
cos=set((f'run_{r}',s) for r,s in c[['run','subrun']].itertuples(index=False))
C='run subrun event_id arm x_local y_local tanx tany p0_x p0_y p0_z d_x d_y d_z gated q_per_len x_n_strips x_tan_err chi2dof_x x_cens_frac x_n_flagged t_since_flash_ns trig_this_arm plastic_mv_this_arm wall_mv_this_arm pred_plastic intensity_e10 low_charge point_like hv_ok drift_len_mm liq_A liq_C plastic_A plastic_C'.split()
def f(p):
    s=pq.read_schema(p).names; d=pd.read_parquet(p,columns=[k for k in C if k in s])
    if not len(d): return None
    k=(str(d.run.iloc[0]),str(d.subrun.iloc[0])); d=d[d.gated.fillna(False).astype(bool)]; d=d[d.groupby(['event_id','arm']).event_id.transform('size')==1]
    if k in off: d=d[d.arm.isin(['A','C'])]; d=d[d.groupby('event_id').arm.transform('nunique')==2]; w='mu'
    elif k in cos: return None
    else:
        q=d[d.arm.isin(['A','C'])]; ib=q[(q.groupby('event_id').arm.transform('nunique')==2)&(q.t_since_flash_ns>8e6)]; d=d[d.arm.isin(['A','C','D'])&(d.t_since_flash_ns>3e6)&d.trig_this_arm.fillna(False).astype(bool)]; w='el'
    r=[(w,d)]+([('ib',ib)] if w=='el' else []); o=[]
    for w,d in r:
        d=d.copy(); d['rn']=int(str(k[0])[4:]); d=d.drop(columns=['run','gated'])
        for q in d.columns:
            if d[q].dtype=='float64' and q!='t_since_flash_ns': d[q]=d[q].astype('float32')
        o.append((w,d))
    return o
if __name__=='__main__':
    R=[]
    with Pool(2) as P:
        for r in P.imap(f,p1.files(),chunksize=4):
            if r: R+=r
    for n in('el','mu','ib'):
        q=pd.concat([d for w,d in R if w==n],ignore_index=True)
        for k in('subrun','arm','pred_plastic'): q[k]=q[k].astype('category')
        q.to_parquet(n+'.parquet'); print(n,len(q),q.arm.value_counts().to_dict())
