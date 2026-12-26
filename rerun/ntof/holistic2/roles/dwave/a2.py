"""a2.py -- electronics state against time since flash: baseline level (raw ADC - pedestal), white noise per channel, common mode, for D and (control) A and C."""
import numpy as np, pandas as pd
C='/media/ucla/work/ntof_pass1/ana/ringing/cache/'
E=[0.5,1,2,3,5,8,10,12,14,16,18,20,22,24,26,30,40,80]
rows=[]
for run in ('run_145_stat090_0000','run_104_stat090_0003','run_139_stat090_0003'):
  for feu,p in ((1,'Dx'),(2,'Dy'),(3,'Ax'),(4,'Ay'),(7,'Cx'),(8,'Cy')):
    z=np.load(f'{C}{run}_000_feu{feu}.npz'); A=z['A'].astype(np.float32); ms=z['ms']
    N,ns,_=A.shape; B=A.reshape(N,ns,8,64); c=np.median(B,3); R=(B-c[...,None]).reshape(N,ns,512)
    lev=np.median(A,1)                       # N,512 baseline
    # white noise per chan: second differences
    d=np.diff(A,2,axis=1); wn=1.4826*np.median(np.abs(d),1)/np.sqrt(6)
    ref=np.median(wn[ms>35],0); live=wn/np.maximum(ref,.1)
    for lo,hi in zip(E[:-1],E[1:]):
        m=(ms>=lo)&(ms<hi)
        if m.sum()<10: continue
        l=live[m]; rows.append(dict(run=run[4:7],pl=p,lo=lo,hi=hi,n=int(m.sum()),lev_med=np.median(lev[m]),lev05=np.percentile(lev[m],5),lev95=np.percentile(lev[m],95),noise=np.median(wn[m]),dead_frac=(l<.4).mean(),cm=np.median(c[m].std(1)),negpeak=np.median(R[m].min(1)),))
T=pd.DataFrame(rows); T.to_csv('a2.csv',index=False)
print(T[T.run=='145'].round(2).to_string(index=False)); print(T[(T.run!='145')&T.pl.str.startswith('D')].round(2).to_string(index=False))
