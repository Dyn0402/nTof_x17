"""arms.py -- tracked own-arm triggers per 1e5 captures (captrk's simcap code, same edges) for the captures at the old and at the turned beam place, |x0| at the capsule, A/C -> arms.csv; writes simtrk_turned.parquet"""
import os,sys,numpy as np,pandas as pd; ME='/media/ucla/work/ntof_pass2/holistic6/ref6b/'; os.chdir('/media/ucla/work/ntof_pass2/holistic4/captrk'); sys.path.insert(0,'.'); os.environ.setdefault('X17_SCINT_CAL','new')
from simcap import load; O=[]
for n,p in (('turned',ME+'sim/cn*_arms.parquet'),('old',"sim/al_[0-5]_arms.parquet")):
    N,T,e=load(p)
    if n=='turned': e.to_parquet(ME+'simtrk_turned.parquet')
    for a,i in (('A',2),('C',3)): f=e[e.arm==i].drop_duplicates(['job','seed','event']); k=len(f)/4; r=1e5*k/N; O.append(dict(sample=n,arm=a,N=N,tracked=r,e=r/len(f.drop_duplicates(['job','event']))**.5,ox=f.ox.mean(),oy=f.oy.mean(),oz=f.oz.mean()))
O=pd.DataFrame(O); O.to_csv(ME+'arms.csv',index=False); print(O.round(2).to_string())
