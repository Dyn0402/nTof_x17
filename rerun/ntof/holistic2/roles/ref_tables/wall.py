"""wall.py -- wall group and plastic bar of late single own-trigger tracks, from the slims: B (all classes) and A, C (every 4th sub-run) -> cache/wall.parquet"""
from cm import *; import pandas as pd,numpy as np
F=.0306; LAT=np.array([-17.5,8.4,1.2,0.]); R=[]
for n,f in enumerate(sorted(glob.glob('cache/b/run_*stat*.parquet'))):
    k=os.path.basename(f)[:-8]; P=[]
    b=pd.read_parquet(f,columns=['event_id','x_local','y_local','b_tanx','b_tany','b_v_state','b_v_sd','b_quality','b_clean','b_since_recharge_s','b_since_dip_s','t_since_flash_ns','trig_this_arm','x_q_sum','y_q_sum','t_wall']); b['nt']=b.groupby('event_id').event_id.transform('size'); b=b[b.trig_this_arm&(b.t_since_flash_ns>20e6)&(b.b_v_state>3)&(b.nt==1)]; P.append((1,'B',b.rename(columns=dict(b_tanx='tx',b_tany='ty'))))
    if n%4==0:
        d=pd.read_parquet(f'cache/acd/{k}.parquet',columns=['event_id','arm','x_local','y_local','tanx','tany','t_since_flash_ns','trig_this_arm','gated','low_charge','x_q_sum','y_q_sum','t_wall']); d=d[d.gated.astype(bool)&d.trig_this_arm&~d.low_charge&(d.t_since_flash_ns>20e6)]
        for i,a in((0,'A'),(2,'C')): e=d[d.arm==a]; e=e[~e.duplicated('event_id',keep=False)].drop(columns=['gated','low_charge']); P.append((i,a,e.rename(columns=dict(tanx='tx',tany='ty'))))
    h=pd.read_parquet(f'/media/ucla/work/ntof_pass1/context_r2/slim/ntof_hits_{k}.parquet',columns=['eventId','det','detn','dt_ns','amp'],filters=[('det','<',7),('is_control','==',0),('dt_ns','>',-60.),('dt_ns','<',60.)])
    for i,a,e in P:
        w=h[(h.det==i)&((h.dt_ns-LAT[i]).abs()<30)]; w=w.assign(g=(w.detn-1)//2,mv=w.amp*F); g=w.groupby(['eventId','detn']).mv.max().reset_index(); g['g']=(g.detn-1)//2; g=g.groupby(['eventId','g']).mv.sum().unstack().reindex(columns=range(4)).fillna(0); e=e.merge(g.add_prefix('w'),left_on='event_id',right_index=True,how='left')
        p=h[(h.det==4+i)&((h.dt_ns-LAT[i]).abs()<30)]; p=p.assign(mv=p.amp*F).groupby(['eventId','detn']).mv.max().unstack().reindex(columns=[1,2]).fillna(0); e=e.merge(p.add_prefix('p'),left_on='event_id',right_index=True,how='left'); R.append(e.assign(arm=a,run=int(k.split('_')[1]),key=k))
R=pd.concat(R,ignore_index=True); R.to_parquet('cache/wall.parquet',index=False); print(R.groupby('arm').size())
