"""Is the data/simulation excess width of the horizontal residual a core effect or a tail effect?  Same line fit; s68 of all, and rms inside |r|<0.12, simulated 12B required to be triggered."""
import pandas as pd,numpy as np
from lever_sim import rob
s68=lambda x:(np.quantile(x,.84)-np.quantile(x,.16))/2; R=np.random.default_rng(0); out=[]
M=pd.read_parquet('trkscint.parquet',columns=['arm','x_local','tanx','t_since_flash_ns','Epl']); M=M[M.t_since_flash_ns>25e6]
for a in 'AC':
    d=pd.read_parquet(f'/media/ucla/work/ntof_pass2/g4lib2/b12_digi/b12_{a}.parquet',columns=['file','x_ok','y_ok','x_p0','x_tan_theta','n_tracks','trig','x_quality_ok']); print(a,d[d.file=='lone'].trig.value_counts().to_dict()); d=d[(d.file=='lone')&(d.x_ok==True)&(d.y_ok==True)&(d.n_tracks>=1)]
    for nm,p,t in (('digi',d.x_p0.to_numpy(float)-199.29,d.x_tan_theta.to_numpy(float)),('data',*M[M.arm==a][['x_local','tanx']].to_numpy(float).T)):
        q=(abs(t)<.5)&(abs(p)<170); p,t=p[q],t[q]; k,r=rob(p,t); r=r-np.median(r); f=lambda r:(s68(r),np.std(r[abs(r)<.12]),np.mean(abs(r)>.15)); v=f(r); n=min(len(r),20000); e=np.std([f(R.choice(r,n)) for _ in range(60)],0)*np.sqrt(n/len(r)); out.append(dict(arm=a,s=nm,n=len(r),s68=v[0],e68=e[0],core=v[1],ecore=e[1],out15=v[2],eout=e[2]))
O=pd.DataFrame(out); print(O.round(4).to_string()); O.to_csv('lever_core.csv',index=False)
g=np.random.default_rng(1)
for a in 'AC':
    s,d=O[(O.arm==a)&(O.s=='digi')].iloc[0],O[(O.arm==a)&(O.s=='data')].iloc[0]
    # admixture f of a flat component (|r| up to 0.5) needed for the outside fraction, and the s68 it gives
    f=(d.out15-s.out15)/(0.7-s.out15); x=np.r_[g.normal(0,s.s68,int(1e6*(1-f))),g.uniform(-.5,.5,int(1e6*f))]; print(a,'flat admixture',round(f,3),'-> s68',round(s68(x),4),'data',round(d.s68,4))
