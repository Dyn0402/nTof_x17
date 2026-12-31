"""l1.py -- single own-trigger tracks 26-76 ms, any quality: slope seen against the slope expected from the place (capsule axis), A, C, D. -> sing.parquet"""
import glob,numpy as np,pandas as pd
C=['event_id','arm','trig_arm','t_since_flash_ns','gated','point_like','corner_fake','low_charge','d_early','angle_calibrated','p0_x','p0_y','p0_z','d_x','d_y','d_z','q_rel','chi2dof_x','x_n_strips','x_tan_err','tanx_frozen','tan_raw_x','tanx_nomap','x_quality_ok','x_slope_reliable','censored_window','d_hole','x_cens_frac','plastic_mv_this_arm','x_plausible','track_id']
O=[]
for f in sorted(glob.glob('/media/ucla/work/ntof_pass2/stage3_r5/tracks_run_*.parquet')):
    if int(f.split('run_')[-1].split('_')[0])<84: continue
    d=pd.read_parquet(f,columns=C); ms=d.t_since_flash_ns.to_numpy(float)/1e6; k=(ms>=26)&(ms<76)&(d.arm!='B').to_numpy()&(d.arm.map(dict(A=0,B=1,C=2,D=3)).to_numpy()==d.trig_arm.fillna(-1).to_numpy()); d=d[k].copy()
    if len(d)==0: continue
    b=lambda s:s.astype('boolean').fillna(False).to_numpy(bool); d['good']=b(d.gated)&~b(d.point_like)&~b(d.corner_fake)&~b(d.low_charge)&~b(d.d_early)&b(d.angle_calibrated); d['hq']=~b(d.point_like)&~b(d.corner_fake)&~b(d.low_charge)&~b(d.d_early); d['n']=d.groupby('event_id').track_id.transform('size')
    ax=d.arm.isin(['A','C']).to_numpy(); P=d[['p0_x','p0_z']].to_numpy(float); D=d[['d_x','d_z']].to_numpy(float); nr=np.where(ax,P[:,1],P[:,0]); lt=np.where(ax,P[:,0],P[:,1]); dn=np.where(ax,D[:,1],D[:,0]); dl=np.where(ax,D[:,0],D[:,1])
    cn=np.where(ax,-5.7,-12.2); cl=np.where(ax,-12.2,-5.7); s=np.sign(nr); d['u']=lt; d['st']=(lt-cl)/(nr-cn)*s; d['sm']=dl/dn*s; d['run']=int(f.split('run_')[-1].split('_')[0]); O.append(d[['run','event_id','arm','good','hq','n','u','st','sm','q_rel','chi2dof_x','x_n_strips','x_tan_err','p0_y','d_hole','x_cens_frac','plastic_mv_this_arm']])
o=pd.concat(O,ignore_index=True); o.to_parquet('sing.parquet'); print(len(o))
