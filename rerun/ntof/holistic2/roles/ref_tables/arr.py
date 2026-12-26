"""arr.py -- test (5): t_arr_ns against the time of the own-arm wall hit (slims, +-1000 ns, centred by the arm latency) -> cache/arr.parquet"""
from cm import *; import pandas as pd,numpy as np
LAT={0:-17.5,2:1.2,3:0.}; R=[]
for f in sorted(glob.glob('cache/acd/run_*stat*.parquet')):
    k=os.path.basename(f)[:-8]; d=pd.read_parquet(f,columns=['event_id','arm','track_id','x_local','y_local','tanx','tany','gated','low_charge','point_like','corner_fake','t_since_flash_ns','t_arr_ns','t_arr_err_ns','trig_this_arm','trig_arm','dca_source_mm','pred_sipm_bar','x_q_sum','y_q_sum','x_t0','y_t0','f_min']); d=d[d.gated&~d.low_charge&~d.corner_fake&(d.t_since_flash_ns>12e6)&(d.t_since_flash_ns<76e6)]; d['arm']=d.arm.astype(str); d=d[(d.arm!='D')|(d.t_since_flash_ns>26e6)]; d['nt']=d.groupby(['event_id','arm']).track_id.transform('size')
    own=d[d.trig_this_arm&(d.nt==1)&(d.event_id%17==0)]; oth=d[~d.trig_this_arm&(d.trig_arm>=0)]
    h=pd.read_parquet(f'/media/ucla/work/ntof_pass1/context_r2/slim/ntof_hits_{k}.parquet',columns=['eventId','det','detn','dt_ns','amp','is_control'],filters=[('det','<',8),('is_control','==',0)]); h=h[h.eventId.isin(oth.event_id)]; h['mv']=h.amp*.0306
    for a,i in(('A',0),('C',2),('D',3)):
        w=h[(h.det==i)&(h.mv>12)]; o=oth[oth.arm==a]; 
        if not len(o): continue
        t=w.dt_ns-LAT[i]; g=w.assign(t=t).groupby('eventId'); q=g.agg(nw=('t','size'),tmin=('t','min'),tmax=('t','max'),mv=('mv','sum')); big=w.assign(t=t).sort_values('mv').drop_duplicates('eventId',keep='last').set_index('eventId'); q['tw']=big.t; q['bar']=big.detn
        p=h[(h.det==4+i)&(h.mv>40)]; ps=p.assign(t=p.dt_ns-LAT[i]).sort_values('mv').drop_duplicates('eventId',keep='last').set_index('eventId'); q['tp']=ps.t.reindex(q.index)
        o=o.merge(q,left_on='event_id',right_index=True,how='left'); o['kind']='other'; R.append(o.assign(key=k))
    R.append(own.assign(kind='own',key=k))
R=pd.concat(R,ignore_index=True); R.to_parquet('cache/arr.parquet',index=False); print(len(R),R.groupby(['kind','arm']).size())
