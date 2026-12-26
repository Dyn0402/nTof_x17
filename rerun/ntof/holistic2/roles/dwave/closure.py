"""closure.py -- the merge fed with the pass-2 candidates themselves must give back stage3_r4"""
import pandas as pd,numpy as np
K=['tag','event_id','arm','track_id']; a=pd.read_parquet('/media/ucla/work/ntof_pass2/stage3_r4/tracks_run_145_stat090_0000.parquet'); b=pd.read_parquet('merge/closure/tracks_run_145_stat090_0000.parquet'); print(len(a),len(b),'rows through the chain',(b.live_src==1).sum()); b['gated']=b.gated_r4
a=a.set_index(K).sort_index(); b=b.set_index(K).sort_index(); assert a.index.equals(b.index); bad={}
for c in a.columns:
    x,y=a[c],b[c]
    if c=='d_early': continue
    if x.dtype.kind=='f': d=np.nanmax(np.abs(x.to_numpy(float)-y.to_numpy(float))) if x.notna().any() else 0; n=(x.isna()!=y.isna()).sum(); 
    else: d=0; n=int((x.astype(object).where(x.notna(),None).to_numpy()!=y.astype(object).where(y.notna(),None).to_numpy()).sum())
    if d>0 or n: bad[c]=(float(d),int(n))
print('columns that differ (max difference, rows):',bad)
