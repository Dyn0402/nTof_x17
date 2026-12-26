"""dream_red.py -- DREAM tracks of A and C (gated, clean) that point to the capsule: counts per run, class, time bin, pointing -> dream_counts.csv"""
import numpy as np,pandas as pd,os
from sept26_prelim_analysis import pass1_tracks as p1
D='/media/ucla/work/ntof_pass2/holistic2/lifetime/'; E=np.r_[14.,15,16,18,20,22,25,28,32,36,40,45,50,55,60,65,70,74]; print([c for c in p1.campaign_schema('vt').names if any(k in c for k in('inten','bunch','miss','dca','p0_','proton','coinc','low_ch','rclass'))]); O=[]
import re
runs=sorted({int(re.search(r'run_(\d+)_',f.name).group(1)) for f in p1.files(None,'vt')})
for r in runs:
    if r<84: continue
    try: d=p1.read(['run','subrun','arm','event_id','tag','gated','dca_source_mm','low_charge','t_since_flash_ns'],arms=('A','C'),runs=[r])
    except Exception as e: print(r,repr(e)[:100]); continue
    d=d[d.gated&(d.t_since_flash_ns>1.4e7)&(d.t_since_flash_ns<7.4e7)]
    if len(d): d['t']=d.t_since_flash_ns/1e6; O.append(d[['run','subrun','arm','event_id','tag','dca_source_mm','low_charge','t']])
O=pd.concat(O); O.to_parquet(D+'dream_tracks.parquet',index=False); print(len(O)); print(O.groupby('arm').size()); print(np.histogram(O.t,E))
