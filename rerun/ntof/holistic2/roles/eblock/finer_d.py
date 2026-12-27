"""finer_d.py OUT -- acc_blocked_all.csv with chamber D in steps of 0.5 ms between 14 and 26 ms, where D rises from 0.02 to 1.
The shape is acceptance() averaged over the campaign runs; a smooth factor (linear between the bin centres, iterated) makes the average of every 2 ms bin equal to the measured one."""
import sys, numpy as np, pandas as pd
from accept import Acceptance
A=Acceptance(); T=pd.read_csv('acc_blocked_all.csv'); D=pd.read_parquet('donors.parquet'); D=D[(D.tanx.abs()<.5)&(D.tany.abs()<.5)&(D.arm=='D')].sample(300,random_state=5); R=pd.read_csv('run_scale.csv'); O=[T[~((T.arm=='D')&(T.lo>=14)&(T.lo<26))]]
c0=lambda q:q.to_numpy()
for c,I in (('ded',840.),('par',405.)):
    rs=R[(R.arm=='D')&(R.cls==c)]; t=np.arange(14.25,26,.5)
    m=np.array([np.average([A('D',np.full(len(D),x),I,u,c0(D.x_local),c0(D.y_local),c0(D.tanx),c0(D.tany),error=False)[0].mean() for u in rs.run],weights=rs.n_acq) for x in t])
    b=T[(T.arm=='D')&(T.cls==c)&(T.lo>=14)&(T.lo<26)].sort_values('lo'); i=((t-14)//2).astype(int); mid=b.ms.to_numpy(); k=np.ones(len(b)); v=m
    for _ in range(60):
        v=np.minimum(m*np.interp(t,mid,k),1.); k*=np.clip(b.acc.to_numpy()/np.maximum(np.bincount(i,v)/4,1e-6),.7,1.4)
    e=b.err.to_numpy()[i]
    O.append(pd.DataFrame(dict(arm='D',cls=c,lo=t-.25,hi=t+.25,ms=t,n=b.n.to_numpy()[i],acc=v,err=e)))
    print(c,'bin averages',np.round(np.bincount(i,v)/4,3),'measured',b.acc.round(3).tolist(),'factor',k.round(2)); print(np.round(v,3))
pd.concat(O).sort_values(['arm','cls','lo']).round(5).to_csv(sys.argv[1],index=False)
