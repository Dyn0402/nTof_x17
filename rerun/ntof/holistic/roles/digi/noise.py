"""noise.py -- T-b/T-c on waveforms of run_145 tag 000: noise, common mode and hits above 5 sigma of lost (by category), found and quiet triggers"""
from dgc import *
L=pd.read_parquet(O+'lost_events.parquet') if os.path.exists(O+'lost_events.parquet') else None
import glob
for a in 'AC':
    if not os.path.exists(O+f'evnoise_{a}.parquet'): continue
    e=pd.read_parquet(O+f'evnoise_{a}.parquet'); fl=pd.read_parquet(P+f'/holistic/match/flags3/{RUN}_{SUB}.parquet').set_index('eventId')
    c=pd.read_parquet(glob.glob(P+f'/stage2/{RUN}/{SUB}/{a}/*_000_{a}.candidates.parquet')[0],columns=['event_id','plane','p0','tan_theta','q_sum']); n=c.groupby('event_id').plane.nunique(); e['views']=e.eid.map(n).fillna(0).astype(int); e['nh']=e.nhit_x+e.nhit_y; e['w']=e.eid.map(fl['wmv_'+a]); e['p']=e.eid.map(fl['pmv_'+a]); e['g']=np.where(e.base=='L',np.where(e.views==0,'lost, no cand',np.where(e.views==1,'lost, 1 view','lost, 2 views')),e.base)
    print(a); print(e.groupby('g')[['rms_x','rms_y','cm_x','cm_y','nhit_x','nhit_y','w','p']].median().round(2).assign(n=e.groupby('g').size(),nh0=e.groupby('g').nh.apply(lambda z:(z<=4).mean().round(2)),nh90=e.groupby('g').nh.quantile(.9)).to_string())
    for v in ('rms_x','rms_y','cm_x','cm_y'):
        q=np.quantile(e[v],[0,.33,.67,1]); s=e[e.base!='Q']; b=np.digitize(s[v],q[1:-1]); print('  found share by third of',v,[(round((s.base[b==i]=='F').mean(),2),int((b==i).sum())) for i in range(3)])
