import numpy as np,pandas as pd,pyarrow.parquet as pq
O=pd.read_parquet('cache/state.parquet',columns=['run','sub','bunch','v']); O['sub']=O['sub'].astype(str); E=pd.read_parquet('cache/ev.parquet',filters=[('run','in',[147,116,118,156])]); E=E[E.coinc_B&(E.ms>=25)]; E['sub']=E['sub'].astype(str); E=E.merge(O,on=['run','sub','bunch']); E['tag']=E.tag.astype(str); E=E[E.v>4]
import glob
C=['tag','event_id','arm','gated','gated_reco','x_quality_ok','y_quality_ok','x_slope_reliable','y_slope_reliable','x_isochronous','y_isochronous','x_plausible','y_plausible','censored_window','b_box','xy_time_ok','xy_balance_ok','low_charge','x_local','y_local','chi2dof_x','chi2dof_y','x_t0','y_t0','x_tan_theta','y_tan_theta','x_theta_deg','t0_railed','gated_precut']
R=[]
for r in (147,116,118,156):
    for f in glob.glob(f'/media/ucla/work/ntof_pass2/stage3_vt/tracks_run_{r}_stat*.parquet'):
        d=pq.read_table(f,columns=C,filters=[('arm','==','B')]).to_pandas(); d['tag']=d.tag.astype(str); R.append(d)
R=pd.concat(R); 
for c in C[3:]:
    if R[c].dtype==object or str(R[c].dtype) in('bool','boolean'): R[c]=R[c].astype('boolean').fillna(False).astype(bool)
m=E.merge(R,left_on=['tag','ev'],right_on=['tag','event_id'],how='left',indicator=True); m['any']=m._merge=='both'
b=[4,6,8,11,14,17,20,23,26,29,31,34]; g=m.groupby(pd.cut(m.v,b),observed=True); ne=E.groupby(pd.cut(E.v,b),observed=True).size()
def ev(mask): q=m[mask][['tag','ev','v']].drop_duplicates(['tag','ev']); return (q.groupby(pd.cut(q.v,b),observed=True).size()/ne).round(3)
print(pd.DataFrame(dict(n=ne,any=ev(m['any']),both=ev(m['any']&m.x_local.notna()&m.y_local.notna()),gated=ev(m.gated.fillna(False).astype(bool)),precut=ev(m.gated_precut.fillna(False).astype(bool)),**{c:ev(m['any']&m.x_local.notna()&m.y_local.notna()&m[c].fillna(False).astype(bool)) for c in ('x_quality_ok','y_quality_ok','x_plausible','y_plausible','x_slope_reliable','y_slope_reliable')})).to_string())
