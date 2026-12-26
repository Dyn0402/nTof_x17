"""mkb.py -- re-reconstruction test, run_147/stat090_0003: latency of B from the freshly charged tracks, one bundle per velocity class (true v, Magboltz diffusion, t0 pinned), and the event lists."""
import json,sys,subprocess,numpy as np,pandas as pd,os
from gas import *; wB=water(33.2/R,700/GAP); sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17/rerun/ntof')
import pyarrow.parquet as pq
b=pd.read_parquet('cache/bc.parquet',columns=['run','sub','ms','v','x_t0','y_t0','tag','ev','pt'])
# ftst is only in the stage-3 file
f='/media/ucla/work/ntof_pass2/stage3_vt/tracks_run_147_stat090_%04d.parquet'; T=pd.concat([pq.read_table(f%i,columns=['tag','event_id','arm','track_id','x_ftst','y_ftst','x_t0','y_t0','gated'],filters=[('arm','==','B')]).to_pandas() for i in range(21)]); T=T[T.gated.fillna(False).astype(bool)]; T['tag']=T.tag.astype(str)
m=b[(b.v>30)&(b.ms>=20)&b.pt].drop(columns=['x_t0','y_t0']).merge(T,left_on=['tag','ev'],right_on=['tag','event_id']); lat={}
for p in 'xy':
    z=(m[p+'_t0']+10*m[p+'_ftst']).to_numpy(float); c=np.median(z)
    for _ in range(20): c=np.median(z[abs(z-c)<200])
    lat[p]=dict(C=round(float(c),2),source=f'B run_147, v>30, {len(z)} tracks'); print(p,c,1.4826*np.median(abs(z[abs(z-c)<200]-c)))
json.dump(lat,open('reco/latency_B.json','w'))
E=pd.read_parquet('cache/ev.parquet'); E=E[(E.run==147)&(E['sub'].astype(str)=='stat090_0003')&E.coinc_B&(E.ms>=12)]; O=pd.read_parquet('cache/state.parquet',columns=['run','sub','bunch','v']); E['sub']=E['sub'].astype(str); E=E.merge(O,on=['run','sub','bunch'])
CL=dict(I=(24,40),II=(14,24),III=(8,14),IV=(5,8)); 
import ntof_bundle as NB
for c,(lo,hi) in CL.items():
    e=E[(E.v>=lo)&(E.v<hi)]; np.savetxt(f'reco/ev_{c}.txt',e.ev,fmt='%d'); v=float(e.v.median()/.947); EE=Vofv(v,wB)/GAP; D=float(np.interp(EE,EG,DT[1])); Dp=float(np.sqrt((D*D*10)*v*1e-3)); print(c,len(e),'v true',round(v,1),'E',round(float(EE)),'D_T',round(D,4),'Dp',round(Dp,4))
    src='/media/ucla/work/ntof_pass1/bench_bundles/B'
    NB.build('B',f'reco/bundle_{c}',src=src,v=v,kw=dict(x=1.,y=1.),dp=Dp,latency='reco/latency_B.json',t0_sigma=15.,tan_max=.6,mask_era='E2_post_access')
