"""sparks.py -- every recharge pulse of B's drift channel in the HV monitor -> sparks.csv (all runs 1-162), with voltage dip, current, protons and time since the previous one."""
import numpy as np,pandas as pd
E=pd.read_parquet('cache/hv.parquet',columns=['t','run','sub','B_d_v0','B_d_vmon','B_d_imon','A_d_vmon','C_d_vmon','A_d_v0']).sort_values('t').reset_index(drop=True)
t=E.t.to_numpy(); v0=E.B_d_v0.to_numpy(); v=E.B_d_vmon.to_numpy(); i=E.B_d_imon.to_numpy()
# ramps: exclude 90 s after any change of the set voltage and any time when A or C (stable supplies) are away from their set voltage, and gaps/start of files
chg=np.r_[True,(v0[1:]!=v0[:-1])|(np.diff(t)>30)]; tc=t[chg]; last=tc[np.searchsorted(tc,t,'right')-1]
dA=(E.A_d_v0-E.A_d_vmon).to_numpy(); ok=(t-last>60)&(np.nan_to_num(dA)<3)
base=pd.Series(v).rolling(301,center=True,min_periods=5).median().to_numpy(); dip=base-v
h=ok&((dip>0.9)|(i>=0.02))&(base>v0-3); k=np.where(h)[0]; g=np.r_[0,np.cumsum(np.diff(t[k])>5)]
S=pd.DataFrame(dict(g=g,t=t[k],dip=dip[k],i=i[k],run=E.run.to_numpy()[k],sub=E['sub'].astype(str).to_numpy()[k],v0=v0[k])).groupby('g').agg(t=('t','min'),n=('t','size'),dip=('dip','max'),imax=('i','max'),q=('i','sum'),run=('run','first'),sub=('sub','first'),v0=('v0','first'))
B=pd.read_parquet('cache/bunch.parquet').sort_values('t'); bt=B.t.to_numpy(); cp=np.r_[0,np.cumsum(B.pi.to_numpy())]
S['P']=np.r_[np.nan,np.diff(cp[np.searchsorted(bt,S.t.to_numpy())])]/1e16; S['dt']=S.t.diff()/60
S.to_csv('sparks.csv',index=False); print(len(S)); s=S[S.run>=84]; print('run>=84',len(s),'dip>5',(s.dip>5).sum(),'i>0.1',(s.imax>.1).sum()); print(np.histogram(s.dip,[0,.5,1,1.5,2,3,5,8,10,12,14,16,18,20])); print(pd.crosstab(pd.cut(s.dip,[-1,.5,1,1.5,2,3,5,10,20]),pd.cut(s.imax,[-1,0.01,.03,.05,.1,.2,.3,.5])))
b=s[s.dip>5]; print('interval min quantiles',b.dt.quantile([.05,.25,.5,.75,.95]).round(1).tolist())
