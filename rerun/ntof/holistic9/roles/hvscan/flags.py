"""flags.py -- scintillator flags per DREAM event for the scan sub-runs -> flags/<run>__<sub>.parquet"""
import glob,os,re,uproot,pandas as pd,numpy as np
from sept26_prelim_analysis import ntof_center as NC
F=NC.mv_factors(); os.makedirs('flags',exist_ok=True); G={}
for f in sorted(glob.glob('nh/*.root')):
    m=re.match(r'ntof_hits_(run_\d+)_(.+)_(2\d{5})\.root',os.path.basename(f)); G.setdefault((m[1],m[2]),[]).append((int(m[3]),f))
for (r,s),L in G.items():
    o=f'flags/{r}__{s}.parquet'
    if os.path.exists(o): continue
    out=[]
    for nr,f in L:
        F0=uproot.open(f); e=F0['events'].arrays(library='pd'); b=F0['bunches'].arrays(['bunch','intensity_e10','has_beam'],library='pd').drop_duplicates('bunch'); e['eventId']=e.eventId.astype('int64'); e=e.merge(b,on='bunch',how='left').sort_values('eventId').drop_duplicates('eventId').reset_index(drop=True)
        h=F0['hits'].arrays(['eventId','det','detn','dt_ns','amp','is_control','tof'],library='pd'); h=h[np.abs(h.dt_ns)<120]; h['eventId']=h.eventId.astype('int64')
        k=e[e.is_flash==0].reset_index(drop=True); k['bunch_key']=k.bunch
        fl,info=NC.trigger_flags(k,h,F); d=e.merge(fl,on='eventId',how='left'); d['ntof_run']=nr; out.append(d)
    d=pd.concat(out).sort_values('eventId'); d.to_parquet(o); q=d[d.is_flash==0]; print(r,s,len(d),'arm',q.trig_arm.value_counts(normalize=True).round(3).to_dict(),'lat',info['arm_latency'].round(1),'late share',round((q.t_dream_ns>25e6).mean(),3),flush=True)
