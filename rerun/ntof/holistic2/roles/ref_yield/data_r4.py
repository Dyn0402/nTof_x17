"""data_r4.py -- late tracks (>= 40 ms) of stage3_r4 for the pose fit, own trigger required, all four arms (B: quality I-III clean, b_tanx/b_tany). -> cache/r4_{A,B,C,D}.parquet (run, ms, pos, disp, hgt)"""
import numpy as np,pandas as pd,pyarrow.dataset as ds
from sept26_prelim_analysis import pass1_tracks as P1,capsule_tof as CT
from ntof_tracking.reco import geometry as GEO
C=['run','gated','x_t0','y_t0','tanx','tany','b_tanx','b_tany','b_quality','p0_x','p0_y','p0_z','d_x','d_y','d_z','t_since_flash_ns','trig_this_arm','corner_fake']
f=ds.field; R=sorted({'_'.join(x.stem.split('_')[1:3]) for x in P1.files()},key=lambda s:int(s[4:])); R=[r for r in R if int(r[4:])>=84]
for a in 'ACDB':
    o=[]
    for r in R:
        d=P1.read(C,arms=(a,),runs=[r],filter=(f('t_since_flash_ns')>=40e6)&(f('t_since_flash_ns')<75e6)&(f('gated')==True)&(f('trig_this_arm')==True))
        if not len(d): continue
        if a=='B':
            t0,t1=d.b_tanx.to_numpy(float),d.b_tany.to_numpy(float); pos=d.p0_z.to_numpy(float); o.append(pd.DataFrame(dict(run=int(r[4:]),ms=d.t_since_flash_ns/1e6,pos=pos,tx=t0,ty=t1,y=d.p0_y.to_numpy(float),q=d.b_quality.to_numpy(),x0=d.p0_x.to_numpy(float)))); continue
        d=d[(d.x_t0<=300)&(d.y_t0<=300)]; c,n=CT.VIEW[a]; t=-d['p0_'+n]/d['d_'+n]; o.append(pd.DataFrame(dict(run=int(r[4:]),ms=d.t_since_flash_ns/1e6,pos=d['p0_'+c],disp=t*d['d_'+c],hgt=d.p0_y+t*d.d_y,cf=d.corner_fake.fillna(False).astype(bool))))
    q=pd.concat(o,ignore_index=True)
    if a=='B':
        D=GEO.STRIP_DIST['B']; s=-np.sign(np.polyfit(q.tx,q.pos,1)[0]); sy=-np.sign(np.polyfit(q.ty,q.y,1)[0]); q['disp']=s*D*q.tx; q['hgt']=q.y+sy*D*q.ty; print('B signs',s,sy,'plane x',q.x0.median(),D)
    q=q[np.isfinite(q.pos)&np.isfinite(q.disp)&np.isfinite(q.hgt)]; q.to_parquet(f'cache/r4_{a}.parquet'); x0=CT.crossing(q.pos,q.disp); print(a,len(q),'crossing',np.round(x0[:2],2),'runs',q.run.nunique(),flush=True)
