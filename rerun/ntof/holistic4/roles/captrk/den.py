"""den.py -- triggers per class and 0.5 ms bin (runs >= 84): recorded, dead-time corrected (live_corrected.csv of eeff where it differs), own-arm, pulses, protons; with hv_ok of each arm -> den.csv; also silent triggers (B or D alone) per arm"""
import numpy as np,pandas as pd; from sept26_prelim_analysis import pass1_tracks as p1
E=np.r_[np.arange(1.5,30,.5),np.arange(30,75,1.)]; k=len(E)-1; runs=sorted({'_'.join(f.stem.split('_')[1:3]) for f in p1.triggers_dir().glob('triggers_run_*.parquet')}); O={}
for run in runs:
    if int(run[4:])<84: continue
    t=p1.read_triggers(['t_wall','ntof_run','bunch','in_bunch','intensity_e10','has_beam','t_since_flash_ns','is_flash','trig_A','trig_B','trig_C','trig_D','has_flags'],[run]); t=t[t.in_bunch&t.has_beam&(t.intensity_e10>50)]; ms=t.t_since_flash_ns.to_numpy(float)/1e6; i=np.digitize(ms,E)-1; ok=~t.is_flash.to_numpy(bool)&(i>=0)&(i<k); cl=np.where(t.intensity_e10>=600,'ded','par'); T={a:t['trig_'+a].fillna(False).to_numpy(bool) for a in 'ABCD'}
    for a in 'ACD':
        hv=p1.hv_ok(t.t_wall,a); sil=~T['A']&~T['C']&(T['B']|T['D'])
        for c in('ded','par'):
            s=hv&(cl==c); p=t[s][['ntof_run','bunch','intensity_e10']].drop_duplicates(['ntof_run','bunch']); z=O.setdefault((a,c,int(run[4:])%2),[np.zeros(k) for _ in range(4)]+[0,0.]); s2=s&ok
            for n,m in enumerate((s2,s2&T[a],s2&sil,s2&~t.has_flags.to_numpy(bool))): z[n]+=np.bincount(i[m],minlength=k)
            z[4]+=len(p); z[5]+=p.intensity_e10.sum()*1e10
pd.concat([pd.DataFrame(dict(arm=a,cls=c,odd=o,lo=E[:-1],hi=E[1:],rec=z[0],own=z[1],silent=z[2],unk=z[3],pulses=z[4],protons=z[5])) for (a,c,o),z in O.items()]).to_csv('den.csv',index=False)
