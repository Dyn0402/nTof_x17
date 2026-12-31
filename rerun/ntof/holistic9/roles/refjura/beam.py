import pandas as pd,glob,pyarrow.parquet as pq
from multiprocessing import Pool
C='run tag event_id arm track_id p0_x p0_y p0_z d_x d_y d_z tanx tany gated gated_uncensored in_acceptance x_quality_ok y_quality_ok x_n_strips y_n_strips point_like low_charge corner_fake wall_A wall_C trig_A trig_C coinc_A coinc_C plastic_A plastic_C t_since_flash_ns intensity_e10 q_total path_len_mm hv_ok t_arr_ns x_slope_reliable y_slope_reliable drift_len_mm'.split()
def f(p):
    n=pq.read_schema(p).names
    if 'coinc_A' not in n: return None
    t=pd.read_parquet(p,columns=[c for c in C if c in n]); t=t[t.arm.isin(['A','C'])&t.t_since_flash_ns.between(12e6,76e6)&t.hv_ok.fillna(True).astype(bool)]
    for c in('wall_A','wall_C','trig_A','trig_C','coinc_A','coinc_C','plastic_A','plastic_C'): t[c]=t[c].fillna(False).astype(bool)
    for c in t:
        if t[c].dtype=='float64': t[c]=t[c].astype('float32')
    return t
if __name__=='__main__':
    with Pool(3) as P: L=[x for x in P.map(f,sorted(glob.glob('../../stage3_r5/tracks_*.parquet')),chunksize=8) if x is not None and len(x)]
    d=pd.concat(L,ignore_index=True); d['tag']=d.tag.astype('category'); d['arm']=d.arm.astype('category'); d.to_parquet('beam.parquet'); print(len(d)); g=d[d.gated]
    for a,b in('AC','CA'): x=g[g.arm==a]; print(a,'tracks',len(x),'own trig %.3f other trig %.3f coinc own %.3f coinc other %.3f wall other %.3f'%(x['trig_'+a].mean(),x['trig_'+b].mean(),x['coinc_'+a].mean(),x['coinc_'+b].mean(),x['wall_'+b].mean()))
