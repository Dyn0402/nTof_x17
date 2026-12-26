"""rates.py -- gated tracks per trigger on r4 with pass1_tracks.denominators, next to the old recipe (triggers with a Micromegas hit, coinc flag of the old view, gated_r3). -> rates.csv"""
import numpy as np,pandas as pd,glob,os; from sept26_prelim_analysis import pass1_tracks as P
E=np.array([1.05,5,12,26,40,74.]); b=lambda s:s.astype('boolean').fillna(False).to_numpy(bool); acc=np.zeros((4,5,4)); 
for f in P.files():
    s=f.stem
    if not (P.triggers_dir()/f'triggers{s[6:]}.parquet').exists(): continue
    d=pd.read_parquet(f,columns=['arm','event_id','t_since_flash_ns','is_flash','bunch','gated','gated_r3','hv_ok','trig_this_arm','coinc_this_arm_old','intensity_e10']); ms=d.t_since_flash_ns.to_numpy(float)/1e6; i=np.digitize(ms,E)-1
    ok=(i>=0)&(i<5)&(d.intensity_e10.to_numpy(float)>50)
    for k,a in enumerate('ABCD'):
        m=ok&(d.arm==a).to_numpy()
        for j,q in enumerate((b(d.gated)&b(d.trig_this_arm),b(d.gated),b(d.gated_r3)&(d.coinc_this_arm_old.astype('Float64').fillna(0).to_numpy(float)==1),b(d.gated_r3)&b(d.trig_this_arm))):
            z=m&q; e=d.event_id.to_numpy()[z]; ii=i[z]; u=pd.DataFrame(dict(e=e,i=ii)).drop_duplicates(); acc[k,:,j]+=np.bincount(u.i,minlength=5)
R=[]
for k,a in enumerate('ABCD'):
    D=P.denominators(E,arm=a)
    for j in range(5):
        r=D.iloc[j]; n=acc[k,j]; R.append(dict(arm=a,lo=E[j],hi=E[j+1],n_arm=r.n_arm,n_recorded=r.n_recorded,n_with_hit=r.n_with_hit,w_live=r.w_live,ev_trig=n[0],per_own_trigger=100*n[0]/r.n_arm,err=100*np.sqrt(n[0])/r.n_arm,all_per_recorded=100*n[1]/r.n_recorded,all_per_with_hit=100*n[1]/r.n_with_hit,old_flag=n[2],new_flag_same_gate=n[3]))
R=pd.DataFrame(R); R['hit_bias_%']=100*(R.n_recorded/R.n_with_hit-1); R['old_flag_loss_%']=100*(1-R.old_flag/R.new_flag_same_gate); R.to_csv('rates.csv',index=False); print(R.round(3).to_string())
