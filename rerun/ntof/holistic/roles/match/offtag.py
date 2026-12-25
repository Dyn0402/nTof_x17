"""offtag.py -- late single tracks (A, C) with their arrival time from the wall: in time (own arm legs) or off time (one own-arm wall pair at 30..700 ns, nothing in time in that arm).  -> tag_AC.parquet"""
from common import *; import pandas as pd,numpy as np
from flags3 import FM
T=pd.read_parquet('trk_late.parquet'); T=T[(T.t_since_flash_ns>20e6)&T.arm.isin(['A','C'])&~T.low_charge.fillna(False).astype(bool)&~T.x_split_child.fillna(False).astype(bool)&~T.y_split_child.fillna(False).astype(bool)]
T['n']=T.groupby(['run','subrun','event_id','arm'],observed=True).track_id.transform('size'); T=T[T.n==1]
T['own']=np.where(T.arm=='A',T.m_A,T.m_C).astype(bool); T['wo']=np.where(T.arm=='A',T.wmv_A,T.wmv_C); R=[]
C2='/media/ucla/work/ntof_pass1/context_r2'
for (run,sub),q in T[~T.own&(T.wo<8)].groupby(['run','subrun'],observed=True):
    h=pd.read_parquet(f'{C2}/slim/ntof_hits_{run}_{sub}.parquet',columns=['eventId','det','detn','dt_ns','amp'],filters=[('det','in',[0,2]),('is_control','==',0),('eventId','in',q.event_id.unique().tolist())])
    for a,d in(('A',0),('C',2)):
        w=q[q.arm==a]; x=h[(h.det==d)&h.eventId.isin(w.event_id)]; x=x.assign(g=(x.detn-1)//2,e=(x.detn-1)%2,mv=x.amp*FM[d,1])
        m=x[x.e==0].merge(x[x.e==1],on=['eventId','g']); m=m[(m.dt_ns_x-m.dt_ns_y).abs()<15]; m['s']=m.mv_x+m.mv_y; m['off']=(m.dt_ns_x+m.dt_ns_y)/2-dict(A=-16.,C=2.)[a]; m=m[(m.s>18)&(m.off.abs()<900)]
        m=m.sort_values('s').drop_duplicates(['eventId','g'],keep='last'); k=m.groupby('eventId').off.agg(['size','first']); k=k[k['size']==1]
        w=w.merge(k['first'].rename('off'),left_on='event_id',right_index=True); R.append(w)
R=pd.concat(R); R=R[R.off.abs()>30]; I=T[T.own].groupby('arm',observed=True).sample(60000,random_state=1); I['off']=0.
D=pd.concat([I,R]); D['intime']=D.own; D.to_parquet('tag_AC.parquet'); print(R.groupby('arm',observed=True).off.describe()); print(np.histogram(R.off,np.arange(-900,901,100)))
print('own-arm not in time',(~T.own).groupby(T.arm,observed=True).sum(),len(T))
