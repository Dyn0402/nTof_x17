"""ang.py -- single late own-trigger tracks (no gate): measured tan_x against the value for a straight line from the capsule axis at the hit position. A, C, D. -> ang.parquet"""
import glob,sys,os,numpy as np,pandas as pd; from pathlib import Path; import pyarrow.parquet as pq
V='/media/ucla/work/ntof_pass2/stage3_r5/'; b=lambda s:s.astype('boolean').fillna(False).to_numpy(bool); C=['run','event_id','arm','gated','point_like','corner_fake','low_charge','d_early','angle_calibrated','t_since_flash_ns','trig_arm','p0_x','p0_y','p0_z','d_x','d_y','d_z','x_local','y_local','tanx','tany','q_rel','track_id']; O=[]
for f in sorted(glob.glob(V+'tracks_run_*.parquet')):
    if int(Path(f).stem.split('_')[2])<84: continue
    h=set(pq.read_schema(f).names); d=pd.read_parquet(f,columns=[c for c in C if c in h]); ms=d.t_since_flash_ns/1e6; d=d[(ms>=26)&(ms<76)&d.arm.isin(['A','C','D'])&(d.trig_arm==d.arm.map(dict(A=0,B=1,C=2,D=3)))]
    if len(d)==0: continue
    d=d[~b(d.point_like)&~b(d.corner_fake)&~b(d.low_charge)&~b(d.d_early)&np.isfinite(d.d_z)]; O.append(d)
d=pd.concat(O,ignore_index=True); d['g']=b(d.gated); d['cal']=b(d.angle_calibrated); z=d.arm.isin(['A','C']); w=np.where(z,d.d_z,d.d_x); h=np.where(z,d.d_x,d.d_z)/w; v=d.d_y/w
CAP=np.array([-12.2,-35.,-5.7]); AX=np.array([-.082,1.,.097]); yy=np.where(True,0,0); R=np.where(z,d.p0_z-CAP[2],d.p0_x-CAP[0]); y0=d.p0_y-R*v; xc=np.where(z,CAP[0]+AX[0]*(y0-CAP[1]).clip(-45,45),CAP[2]+AX[2]*(y0-CAP[1]).clip(-45,45)); d['h']=h; d['hexp']=(np.where(z,d.p0_x,d.p0_z)-xc)/R; d['v']=v; d['yc']=y0; d.to_parquet('ang.parquet'); print(d.groupby(['arm','g','cal']).size())
s=np.sign(np.where(z,d.p0_z,d.p0_x)); d['side']=d.h*s; d['e']=d.hexp*s   # side > 0: hit towards +x (A, C) or +z (D)
E=[-.9,-.75,-.6,-.5,-.4,-.3,-.15,0,.15,.3,.4,.5,.6,.75,.9]; O=[]
for a in 'ACD':
    q=d[(d.arm==a)&(d.yc-CAP[1]).abs().lt(45)]; r=(q.side-q.e); gb=q.groupby(pd.cut(q.e,E),observed=False); O.append(pd.DataFrame({f'{a} n':gb.size(),f'{a} med':gb.apply(lambda t:(t.side-t.e).median()*1e3),f'{a} s68':gb.apply(lambda t:np.percentile((t.side-t.e-(t.side-t.e).median()).abs(),68)*1e3 if len(t)>9 else np.nan),f'{a} <.5':gb.apply(lambda t:(t.side.abs()<.5).mean()),f'{a} >.15 flat':gb.apply(lambda t:((t.e.abs()-t.side.abs())>.15).mean()),f'{a} >.25 flat':gb.apply(lambda t:((t.e.abs()-t.side.abs())>.25).mean())}))
print(pd.concat(O,axis=1).round(3).to_string())
