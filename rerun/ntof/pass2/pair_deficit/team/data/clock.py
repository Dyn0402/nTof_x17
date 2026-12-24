"""clock.py -- dead-time-free late trigger clock: hazard of the next trigger after a dead time TD, from every DREAM trigger of every bunch (post-access production). -> clock.csv, fits"""
import numpy as np,pandas as pd,glob,csv,re,sys
from scipy.optimize import curve_fit
W='/media/ucla/work/ntof_pass2/'; fs=sorted(glob.glob(W+'ana/trigtime/trigtime_run_*.parquet'))
fs=[f for f in fs if not re.search('run_(79|81)_',f)]
P=[]; nb=0
for f in fs:
    d=pd.read_parquet(f)
    if not len(d) or 't_pred_ns' not in d: continue
    q=d[d.bunch>0][['bunch','is_flash','t_dream_ns']].dropna().sort_values(['bunch','t_dream_ns'],kind='stable')
    if not len(q): continue
    q=q[q.groupby('bunch').is_flash.transform('max')>0]          # bunches whose flash is recorded
    nx=q.groupby('bunch').t_dream_ns.shift(-1)
    P.append(np.c_[q.t_dream_ns/1e6,nx/1e6]); nb+=q.bunch.nunique()
A=np.concatenate(P); print('sub-runs',len(P),'bunches',nb,'triggers',len(A)); np.savez('clock_pairs.npz',A=A.astype('f4'),nb=nb)
t0,t1=A.T; END=74.9; t1=np.where(np.isnan(t1)|(t1>END),np.inf,t1)
# hazard against the gap since the previous trigger, for previous triggers at 25-35 ms
m=(t0>25)&(t0<35); g=(t1-t0)[m]; e=np.r_[0,.2,.21,.22,.23,.24,.25,.3,.35,.4,.5,.6,.8,1,1.2,1.5,2,2.5,3,4,5,7]
n=np.histogram(g,e)[0]; ex=np.array([np.clip(np.minimum(g,b)-a,0,None).sum() for a,b in zip(e[:-1],e[1:])]); print('hazard [kHz] vs gap:'); print(pd.DataFrame(dict(lo=e[:-1],n=n,h=n/ex,err=np.sqrt(n)/ex)).round(4).to_string())
R=[]
B=np.r_[np.arange(1,12,1),np.arange(12,30,2),np.arange(30,75,3)]*1.
for TD in (.3,.6,1.,2.):
    s=t0+TD; E=np.minimum(t1,END)
    for a,b in zip(B[:-1],B[1:]):
        live=np.clip(np.minimum(E,b)-np.maximum(s,a),0,None).sum(); k=((t1>=a)&(t1<b)&(t1>s)).sum(); R.append(dict(TD=TD,lo=a,hi=b,k=k,live_ms=live,kHz=k/live,err=k**.5/live,raw_kHz=((t0>=a)&(t0<b)).sum()/nb/(b-a)))
R=pd.DataFrame(R); R.to_csv('clock.csv',index=False); print(R.pivot(index='lo',columns='TD',values='kHz').assign(raw=R[R.TD==.3].set_index('lo').raw_kHz).round(3).to_string())
