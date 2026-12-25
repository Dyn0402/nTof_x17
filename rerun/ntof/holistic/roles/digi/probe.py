"""probe.py -- T-c for through-goers: candidates (gated or not) of the probe chamber near the predicted crossing, per view.  -> probe.parquet"""
from dgc import *; import glob; from ntof_tracking.run145_target_imaging import STRIP_MAP_HALF as HF
d=pd.read_parquet(O+'single.parquet'); d=d[d.match].reset_index(drop=True); d['i']=d.index; R=[]
for (r,s,t,b),q in d.groupby(['run','subrun','tag','probe']):
    f=f'{P}/stage2/{r}/{s}/{b}/{r}_{s}_{t}_{b}.candidates.parquet'
    if not os.path.exists(f): continue
    c=pd.read_parquet(f,columns=['event_id','plane','p0','tan_theta','q_sum','n_strips','track_id','track_gated','plausible','quality_ok','chi2','dof','rescued','n_flagged_strips'],filters=[('event_id','in',q.event_id.tolist())]); R.append(q[['i','event_id']].merge(c,on='event_id',how='left'))
R=pd.concat(R); R.to_parquet(O+'probe_cand.parquet',index=False); d.to_parquet(O+'probe.parquet',index=False); print(len(d),R.i.nunique())
