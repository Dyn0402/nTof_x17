"""gate2.py -- when are the tracks that det_a_intra --tan-max-true keeps but `gated` rejects, and why? -> gate2.csv"""
import glob,numpy as np,pandas as pd; b=lambda s:s.astype('boolean').fillna(False).to_numpy(bool); O=[]
for f in sorted(glob.glob('/media/ucla/work/ntof_pass2/stage3_r4/tracks_run_*stat*.parquet'))[::6]:
    if int(f.split('_run_')[1].split('_')[0])<84: continue
    d=pd.read_parquet(f,columns=['arm','gated','gated_r3','gated_reco','tanx','tany','x_t0','y_t0','angle_calibrated','censored_window','low_charge','t_since_flash_ns'],filters=[('arm','in',['A','C'])]); d=d[d.t_since_flash_ns.notna()]
    k=b(d.gated_reco)&(d.tanx.abs()<.5).to_numpy(bool)&(d.tany.abs()<.5).to_numpy(bool)&b(d.angle_calibrated)&(d.x_t0<=300).to_numpy(bool)&(d.y_t0<=300).to_numpy(bool)&~b(d.gated); q=d[k]
    O.append(pd.DataFrame(dict(arm=q.arm.astype(str),r3=b(q.gated_r3),cens=b(q.censored_window),low=b(q.low_charge),t=pd.cut(q.t_since_flash_ns/1e6,[0,2,5,8,12,26,80]).astype(str))))
g=pd.concat(O).groupby(['arm','t','cens','low','r3']).size().reset_index(name='n'); print(g.to_string()); g.to_csv('gate2.csv',index=False)
