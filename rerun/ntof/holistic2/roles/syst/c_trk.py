"""c_trk.py -- slim late table (26-76 ms, beam, own arm fired) of gated tracks from stage3_r4 -> cache/late_trk.parquet (one row per track)"""
import glob,numpy as np,pandas as pd,pyarrow.parquet as pq,pyarrow.compute as pc
from concurrent.futures import ProcessPoolExecutor as PP
T='/media/ucla/work/ntof_pass2/holistic2/tables/stage3_r4/'
C=['run','subrun','tag','event_id','arm','ntof_run','bunch','t_since_flash_ns','t_wall','intensity_e10','gated','trig_this_arm','point_like','corner_fake','low_charge','p0_x','p0_y','p0_z','d_x','d_y','d_z','tanx','tany','wall_mv_this_arm','plastic_mv_this_arm','q_total','q_rel','t_arr_ns','b_miss_mm','v_t']
def go(f):
    p=pq.ParquetFile(f); L=[]
    for g in range(p.metadata.num_row_groups):
        t=p.read_row_group(g,columns=C); m=pc.and_(pc.and_(t['gated'],pc.greater(t['t_since_flash_ns'],26e6)),pc.less(t['t_since_flash_ns'],76e6)); t=t.filter(m)
        if t.num_rows: L.append(t.to_pandas())
    if not L: return None
    t=pd.concat(L,ignore_index=True); t=t[t.intensity_e10>50]
    r=lambda c:t[c].to_numpy(float); n=np.hypot(r('d_x'),r('d_z')); t['s']=((r('p0_x')+12.2)*r('d_z')-(r('p0_z')+5.7)*r('d_x'))/n
    for c in t.select_dtypes('float64'): 
        if c!='t_wall': t[c]=t[c].astype('float32')
    return t.drop(columns=['p0_y','d_x','d_y','d_z'])
if __name__=='__main__':
    F=[f for f in sorted(glob.glob(T+'*.parquet'))]
    with PP(2) as p: R=[r for r in p.map(go,F,chunksize=2) if r is not None and len(r)]
    R=pd.concat(R,ignore_index=True)
    for c in('run','subrun','tag','arm'): R[c]=R[c].astype('category')
    R.to_parquet('cache/late_trk.parquet'); print(R.shape); print(R.groupby('arm',observed=True).agg(n=('s','size'),own=('trig_this_arm','mean'),pt=('point_like','mean'),smed=('s','median'),far=('s',lambda x:(x.abs()>60).mean())))
