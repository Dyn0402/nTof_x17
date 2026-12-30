"""f1.py -- late (26-76 ms) tracked own triggers of A, B, C, D: share that does not point to the capsule. Histogram of the crossing point of the line with the plane through the source axis (horizontal view) and of the height there."""
import sys,os,glob; HERE=os.getcwd(); P2='/media/ucla/work/ntof_pass2/holistic4/pairs2'; sys.path.insert(0,P2); os.chdir(P2)
import numpy as np,pandas as pd; from pathlib import Path; from pairs import orient; import pyarrow.parquet as pq; os.chdir(HERE)
V='/media/ucla/work/ntof_pass2/stage3_r5/'; b=lambda s:s.astype('boolean').fillna(False).to_numpy(bool); C=['event_id','arm','gated','point_like','corner_fake','low_charge','d_early','angle_calibrated','t_since_flash_ns','trig_arm','p0_x','p0_y','p0_z','d_x','d_y','d_z','x_local','b_tanx','b_tany','track_id']
O=[]
for f in sorted(glob.glob(V+'tracks_run_*.parquet')):
    if int(Path(f).stem.split('_')[2])<84: continue
    h=set(pq.read_schema(f).names); d=pd.read_parquet(f,columns=[c for c in C if c in h])
    for c in C:
        if c not in d: d[c]=np.nan
    ms=d.t_since_flash_ns/1e6; off=(~np.isfinite(ms)).mean()>.999; d['ms']=ms
    d=d[b(d.gated)&~b(d.point_like)&~b(d.corner_fake)&~b(d.low_charge)&~b(d.d_early)&(b(d.angle_calibrated)|(d.arm=='B'))]
    if not off: d=d[(d.ms>=8)&(d.ms<76)&(d.trig_arm==d.arm.map(dict(A=0,B=1,C=2,D=3)))]
    d=d[np.isfinite(d.d_z)|((d.arm=='B')&np.isfinite(d.b_tanx))]
    if len(d)==0: continue
    d=orient(d.copy()); d['off']=off; d['run']=Path(f).stem[7:]; O.append(d[['run','event_id','arm','ms','off','p0_x','p0_y','p0_z','d_x','d_y','d_z']])
pd.concat(O,ignore_index=True).to_parquet('single_tracks.parquet'); d=pd.concat(O); print(d.groupby(['off','arm']).size())
