"""Overall width of the horizontal residual: digitised + reconstructed lone 12B electrons against data (>= 25 ms), same robust line and cuts."""
import pandas as pd,numpy as np
from lever_sim import rob
s68=lambda x:(np.quantile(x,.84)-np.quantile(x,.16))/2; R=np.random.default_rng(0)
M=pd.read_parquet('trkscint.parquet',columns=['arm','x_local','y_local','tanx','tany','t_since_flash_ns']); M=M[(M.t_since_flash_ns>25e6)]
for a in 'AC':
    d=pd.read_parquet(f'/media/ucla/work/ntof_pass2/g4lib2/b12_digi/b12_{a}.parquet',columns=['file','x_ok','y_ok','x_p0','y_p0','x_tan_theta','y_tan_theta','x_quality_ok','y_quality_ok','n_tracks']); d=d[(d.file=='lone')&(d.x_ok==True)&(d.y_ok==True)&(d.n_tracks>=1)]
    for nm,p,t in (('digi',d.x_p0.to_numpy(float)-199.29,d.x_tan_theta.to_numpy(float)),('data',*M[M.arm==a][['x_local','tanx']].to_numpy(float).T)):
        q=(abs(t)<.5)&(abs(p)<170); p,t=p[q],t[q]; k,r=rob(p,t); s=s68(r); e=np.std([s68(R.choice(r,min(len(r),20000))) for _ in range(40)])*np.sqrt(min(len(r),20000)/len(r)); print(a,nm,len(r),'b',k[1].round(5),'s68',s.round(4),'+-',e.round(4),'far >.3',np.mean(abs(r)>.3).round(4))
