"""val_cache.py -- own-wall gated tracks of A, C before 14 ms (and D before 30 ms) with acceptance(); -> val.parquet"""
import pandas as pd,numpy as np,glob,sys
from accept import Acceptance
A=Acceptance(); R=[]; c=['run','subrun','tag','event_id','arm','x_local','y_local','tanx','tany','gated','t_since_flash_ns','dca_source_mm','intensity_e10','wall_A','wall_C','wall_D']
for f in sorted(glob.glob('/media/ucla/work/ntof_pass2/stage3_r4/tracks_run_*_stat090_*.parquet')):
    d=pd.read_parquet(f,columns=c,filters=[('gated','==',True),('t_since_flash_ns','>',1e6),('t_since_flash_ns','<',30e6),('arm','in',['A','C'])])
    for q in ('run','subrun','tag','arm'): d[q]=d[q].astype(str)
    d['ms']=d.t_since_flash_ns/1e6; w=np.where(d.arm=='A',d.wall_A.fillna(False),d.wall_C.fillna(False)).astype(bool); d=d[w&(d.dca_source_mm<40)&d.intensity_e10.notna()]; d['run']=d.run.str[4:].astype(int)
    if len(d): R.append(d.drop(columns=['wall_A','wall_C','wall_D','gated']))
d=pd.concat(R,ignore_index=True); d['p'],d['pe']=A(d.arm.to_numpy(),d.ms,d.intensity_e10,d.run,d.x_local,d.y_local,d.tanx,d.tany); d.to_parquet('val.parquet'); print(len(d),d.groupby('arm').run.nunique().to_dict()); print(d.p.describe())
