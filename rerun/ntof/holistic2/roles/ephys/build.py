"""build.py part npart -- slim caches. cache/trk/<run>_<sub>.parquet: gated tracks of A, C (all times 1-76 ms), B (gated = charged cathode); cache/den/<..>.csv: per pulse class and time bin: recorded triggers, own-arm triggers, pulses, protons."""
import sys,os,numpy as np,pandas as pd; from pathlib import Path; from sept26_prelim_analysis import pass1_tracks as P
os.makedirs('cache/trk',exist_ok=True); os.makedirs('cache/den',exist_ok=True); p,q=int(sys.argv[1]),int(sys.argv[2])
E=np.r_[1.05,1.5,np.arange(2,30,1.),30,35,40,50,60,74]; b=lambda s:s.astype('boolean').fillna(False).to_numpy(bool)
C=['run','subrun','tag','event_id','track_id','arm','ntof_run','bunch','t_since_flash_ns','is_flash','intensity_e10','gated','point_like','corner_fake','angle_calibrated','x_local','y_local','tanx','tany','b_tanx','b_tany','p0_x','p0_y','p0_z','d_x','d_y','d_z','x_t0','y_t0','t_arr_ns','t_arr_err_ns','q_total','q_rel','dca_source_mm','target_y_mm','trig_arm','trig_this_arm','wall_mv_this_arm','plastic_mv_this_arm','pred_plastic','pred_sipm_bar','wall_A','wall_B','wall_C','plastic_A','plastic_B','plastic_C','liq_A','liq_B','liq_C','n_wall_arms','chi2_ex']
F=[f for f in P.files() if (P.triggers_dir()/f'triggers{f.stem[6:]}.parquet').exists()][p::q]
for f in F:
    n=f.stem[7:]; o=f'cache/den/{n}.csv'
    if os.path.exists(o): continue
    d=pd.read_parquet(f,columns=C,filters=[('arm','in',['A','B','C'])]); d['ms']=d.t_since_flash_ns/1e6
    d=d[b(d.gated)&~b(d.is_flash)&(d.ms>=1.05)&(d.ms<74)&(d.intensity_e10>50)]; d=d.drop(columns=['gated','is_flash','t_since_flash_ns']); d['cls']=np.where(d.intensity_e10>=600,'ded','par'); d.to_parquet(f'cache/trk/{n}.parquet',index=False)
    t=pd.read_parquet(P.triggers_dir()/f'triggers{f.stem[6:]}.parquet',columns=['t_wall','ntof_run','bunch','intensity_e10','has_beam','in_bunch','is_flash','t_since_flash_ns','trig_A','trig_B','trig_C','has_flags']); t=t[t.in_bunch&t.has_beam&(t.intensity_e10>50)]
    t['cls']=np.where(t.intensity_e10>=600,'ded','par'); R=[]
    for a in 'ABC':
        z=t if a=='B' else t[P.hv_ok(t.t_wall,a)]
        if a=='B': z=z[P.b_usable(z.ntof_run,z.bunch)] if len(z) else z
        for c,g in z.groupby('cls'):
            u=g.drop_duplicates(['ntof_run','bunch']); i=np.digitize(g.t_since_flash_ns/1e6,E)-1; k=~b(g.is_flash)&(i>=0)&(i<len(E)-1); h=lambda m:np.bincount(i[m],minlength=len(E)-1)
            R.append(pd.DataFrame(dict(arm=a,cls=c,lo=E[:-1],hi=E[1:],rec=h(k),own=h(k&b(g['trig_'+a])),pulses=len(u),protons=u.intensity_e10.sum()/100.)))   # protons in 1e12
    pd.concat(R).assign(key=n,run=int(n.split('_')[1])).to_csv(o,index=False)
