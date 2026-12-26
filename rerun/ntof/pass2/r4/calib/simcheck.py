"""simcheck.py -- the new columns on digitised 12B electrons (holistic/digi, A and C; true time 0, overlay of real triggers): compactness, arrival time, chi2 excess, gain.  -> sim_check.csv, cache/simcol_<arm>.parquet"""
import json,numpy as np,pandas as pd,glob
import feat,trackcols as TC
sg=lambda x:(np.nanquantile(x,.84)-np.nanquantile(x,.16))/2; R=[]
D=pd.concat([pd.read_parquet(f,columns=['arm','own','nt','t_since_flash_ns','low_charge','x_f','y_f','x_q_sum','y_q_sum','chi2dof_x','chi2dof_y','x_t0','y_t0','x_ftst','y_ftst']+[f'{v}_{q}' for v in 'xy' for q in feat.NQ],filters=[('t_since_flash_ns','>=',26e6),('own','==',True)]).astype({'arm':str}) for f in sorted(glob.glob('cache/late/run_145*.parquet'))])
def cols(a,w):
    t,e=TC.arrival(a,w,False); f=np.fmin(w.x_f,w.y_f); c=np.fmax(TC.chi2_excess(a,'x',w.chi2dof_x.to_numpy(float),w.x_q_sum.to_numpy(float)),TC.chi2_excess(a,'y',w.chi2dof_y.to_numpy(float),w.y_q_sum.to_numpy(float))); return t,np.asarray(e),f.to_numpy(float),c
for a in 'AC':
    L=pd.read_parquet(f'../../holistic/digi/sim_legs_{a}.parquet'); E=pd.read_parquet(f'../../holistic/digi/sim_events_{a}.parquet')[['key','kind','ov','n','nr']]; L=L.merge(E,on='key'); w={}
    for v,c in (('x','cx'),('y','cy')):
        z=pd.DataFrame([json.loads(s) for s in L[c]]); f,tc,o=feat.feats(z.t0.to_numpy(float),z.q_profile.map(np.asarray).to_numpy()); w[v+'_f']=f; w[v+'_t0']=z.t0; w[v+'_ftst']=z.ftst; w[v+'_q_sum']=z.q_sum; w['chi2dof_'+v]=z.chi2/z.dof
        for i,q in enumerate(feat.NQ): w[f'{v}_{q}']=o[:,i]
    w=pd.DataFrame(w); t,e,f,c=cols(a,w); L=L.assign(t=t,e=e,f=f,c=c,q=w.x_q_sum+w.y_q_sum); L.drop(columns=['cx','cy']).to_parquet(f'cache/simcol_{a}.parquet')
    d=D[(D.arm==a)&(D.nt==1)&~D.low_charge]; td,ed,fd,cd=cols(a,d)
    for nm,m,(T,Er,F_,Ch) in (('simulation, single true electron',(L.real&(L.nr==1)).to_numpy(),(t,e,f,c)),('simulation, both of two true electrons',(L.real&(L.nr>=2)).to_numpy(),(t,e,f,c)),('simulation, not matched to an electron',(~L.real).to_numpy(),(t,e,f,c)),('data run_145, late own-trigger singles',np.ones(len(d),bool),(td,ed,fd,cd))):
        T,Er,F_,Ch=(np.asarray(q,float)[m] for q in (T,Er,F_,Ch)); g=F_<.85; g2=g&np.isfinite(T); pull=(T-np.nanmedian(T[g]))/Er
        R.append(dict(arm=a,sample=nm,n=int(m.sum()),f_med=np.nanmedian(F_),point_like=np.nanmean(F_>=.85),t_med=np.nanmedian(T[g]),t_s68=sg(T[g]),pull_s68=sg(pull[g]),beyond_240=np.mean(abs(T[g2]-np.nanmedian(T[g]))>240),chi2_ex_med=np.nanmedian(Ch),chi2_ex_above1=np.nanmean(Ch>1),chi2_ex_above15=np.nanmean(Ch>1.5)))
R=pd.DataFrame(R); pd.set_option('display.width',250); print(R.round(4).to_string()); R.to_csv('sim_check.csv',index=False)
