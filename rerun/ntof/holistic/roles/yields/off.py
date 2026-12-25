"""off.py -- cosmic (beam-off) rate per arm from full 80/100 ms windows"""
from lib import *
S0=np.zeros(4);N=0
for r in (224678,224681,224684,224687,224610,224622,224706,224591,224595,224658,224626):
    f=f'{D}coinc/pairs_{r}.npz'
    if not os.path.exists(f): continue
    P,dt,bl,q=prep(r,on=False)
    if len(bl)<50: continue
    T=trig(P,dt=dt); tm=P['t_us'].max()/1e3; tm=100. if tm>81 else 80.; w=tm*1e-3*len(bl); n=np.bincount(T['a'].astype(int),minlength=4); h=np.histogram(T['t'],np.arange(0,81,20))[0]/len(bl)/.02
    print(r,len(bl),tm,'Hz per arm',(n/w).round(2),'+-',(n**.5/w).round(2),'sum',round(n.sum()/w,2),'by 20 ms',h.round(1))
    if r in(224678,224681,224684,224687,224610): S0+=n;N+=w
print('pooled',(S0/N).round(2),(S0**.5/N).round(2),'sum',S0.sum()/N,'live s',N)
