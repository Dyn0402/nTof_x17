"""gate.py -- tracks that det_a_intra --tan-max-true keeps (gated_reco and |tan| < 0.5) although `gated` of the view rejects them. Per arm, all time and >= 12 ms, runs 84+. -> gate.csv"""
import glob,numpy as np,pandas as pd; b=lambda s:s.astype('boolean').fillna(False).to_numpy(bool); O=[]
for f in sorted(glob.glob('/media/ucla/work/ntof_pass2/stage3_r4/tracks_run_*.parquet'))[::6]:
    if int(f.split('_run_')[1].split('_')[0])<84: continue
    d=pd.read_parquet(f,columns=['arm','gated','gated_r3','gated_reco','tanx','tany','x_t0','y_t0','angle_calibrated','censored_window','hv_ok','point_like','corner_fake','t_since_flash_ns'],filters=[('arm','in',['A','C'])]); d=d[d.t_since_flash_ns.notna()]
    k=b(d.gated_reco)&(d.tanx.abs()<.5).to_numpy(bool)&(d.tany.abs()<.5).to_numpy(bool)&(d.x_t0<=300).to_numpy()&(d.y_t0<=300).to_numpy()&b(d.angle_calibrated); g=b(d.gated)&(d.x_t0<=300).to_numpy()&(d.y_t0<=300).to_numpy()&b(d.angle_calibrated); l=(d.t_since_flash_ns>=12e6).to_numpy()
    for a in 'AC':
        m=(d.arm==a).to_numpy()
        for w,z in (('all',m),('>=12 ms',m&l)): O.append(dict(arm=a,win=w,kept_by_det_a_intra=(k&z).sum(),gated=(g&z).sum(),not_gated=(k&~g&z).sum(),censored=(k&z&b(d.censored_window)).sum(),point_like=(g&z&b(d.point_like)).sum(),corner=(g&z&b(d.corner_fake)).sum()))
R=pd.DataFrame(O).groupby(['arm','win']).sum(); print(R); R.to_csv('gate.csv')
