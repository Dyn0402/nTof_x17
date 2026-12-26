"""arr0.py -- late (>= 26 ms) single tracks of A, C, D with their arrival time from the wall: in time (own trigger) or off time (exactly one wall pair of that arm at 30..900 ns, no signal in time) -> cache/arrtag.parquet  (method: match/offtag.py)"""
import pandas as pd,numpy as np,glob,os,ntof_center as NC
from pathlib import Path
FM=NC._mv_factors(Path('/home/dylan/PycharmProjects/nTof_x17')); R=[];I=[]; DET=dict(A=0,C=2,D=3); LAT=dict(A=-16.,C=2.,D=0.); rng=np.random.default_rng(1)
for f in sorted(glob.glob('cache/late/*stat*.parquet')):
    k=os.path.basename(f)[:-8]; d=pd.read_parquet(f); d=d[(d.t_since_flash_ns>26e6)&(d.nt==1)&d.has_flags&d.arm.isin(list('ACD'))&~d.low_charge&~d.x_split_child&~d.y_split_child&d.x_f.notna()&d.y_f.notna()]; d['arm']=d.arm.astype(str)
    i=d[d.own]; I.append(i[rng.random(len(i))<.06].assign(off=0.,intime=True)); o=d[~d.own]
    if not len(o): continue
    h=pd.read_parquet(f'/media/ucla/work/ntof_pass1/context_r2/slim/ntof_hits_{k}.parquet',columns=['eventId','det','detn','dt_ns','amp'],filters=[('det','in',[0,2,3]),('is_control','==',0),('eventId','in',o.event_id.unique().tolist())])
    for a in 'ACD':
        w=o[o.arm==a]; x=h[(h.det==DET[a])&h.eventId.isin(w.event_id)]; x=x.assign(g=(x.detn-1)//2,e=(x.detn-1)%2,mv=x.amp*FM[DET[a],x.detn.to_numpy().astype(int)])
        near=x[(x.dt_ns-LAT[a]).abs()<30].groupby('eventId').mv.max(); w=w[~(w.event_id.map(near).fillna(0)>8)]
        m=x[x.e==0].merge(x[x.e==1],on=['eventId','g']); m=m[(m.dt_ns_x-m.dt_ns_y).abs()<15]; m['s']=m.mv_x+m.mv_y; m['off']=(m.dt_ns_x+m.dt_ns_y)/2-LAT[a]; m=m[(m.s>18)&(m.off.abs()<900)]
        m=m.sort_values('s').drop_duplicates(['eventId','g'],keep='last'); q=m.groupby('eventId').off.agg(['size','first']); q=q[q['size']==1]; w=w.merge(q['first'].rename('off'),left_on='event_id',right_index=True); R.append(w[w.off.abs()>30].assign(intime=False))
D=pd.concat(I+R,ignore_index=True); D.to_parquet('cache/arrtag.parquet'); print(D.groupby(['arm','intime']).size())
