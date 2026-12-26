"""bd.py -- B with D in one event -> cache/bd.parquet: all B rows with both fits, D gated rows"""
from cm import *; import pandas as pd,numpy as np
R=[]
for f in sorted(glob.glob('cache/b/run_*stat*.parquet')):
    k=os.path.basename(f)[:-8]; b=pd.read_parquet(f); b=b[b.b_v_state.notna()&(b.t_since_flash_ns>8e6)]; d=pd.read_parquet(f'cache/acd/{k}.parquet'); d=d[(d.arm=='D')&d.gated.astype(bool)&~d.low_charge]; m=b.drop(columns=['arm']).merge(d[['event_id','x_local','y_local','tanx','tany','t_arr_ns','f_min','track_id','q_rel','dca_source_mm','x_t0','y_t0']],on='event_id',suffixes=('','_D')); m['tag']=m.tag.astype(str); R.append(m.assign(key=k,run=int(k.split('_')[1])))
R=pd.concat(R,ignore_index=True); R.to_parquet('cache/bd.parquet',index=False); print(len(R))
