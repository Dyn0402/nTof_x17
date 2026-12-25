import glob,pandas as pd,numpy as np
from lib import *
fs=sorted(glob.glob('../calo/sim/lib_*.parquet')); d=pd.concat([pd.read_parquet(f) for f in fs]); print(len(fs),d.columns.tolist())
d['w']=d[['g0','g1','g2','g3']].max(axis=1); d['p']=d[['pL','pR']].max(axis=1); n=len(fs)*1e7; f=Nn(1e-3,2)/n
for ew,ep in((.2375,1.67),(.285,2.4),(.285,3.2)):
    q=d[(d.w>=ew)&(d.p>=ep)]; print(ew,ep,'arm triggers',len(q),'per pulse',round(len(q)*f,2),'+-',round(len(q)**.5*f,2),'with gap track',round((q.ntrk>0).mean(),3), q.capture_vol.astype(str).value_counts().head(12).to_dict())
