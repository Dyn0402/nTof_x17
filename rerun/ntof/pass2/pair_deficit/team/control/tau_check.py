"""independent check of data's tau: same hazard, but in classes of bunch intensity (triggers before 20 ms), so that intensity mixing cannot bias it"""
import numpy as np
from scipy.optimize import least_squares
z=np.load('../data/clock_pairs.npz'); A=z['A'].astype(float); END=74.9; t0,t1=A.T
b=np.cumsum(np.r_[True,(np.diff(t0)<0)]); n=np.bincount(b,(t0>3)&(t0<20)); I=n[b]; t1=np.where(np.isnan(t1)|(t1>END),np.inf,t1); print('bunches',b[-1],'early triggers quantiles',np.quantile(n[1:],[.05,.25,.5,.75,.95]))
q=np.quantile(n[1:],[0,.2,.4,.6,.8,1]); q[-1]+=1
def rate(sel,TD,ed):
    a,c=t0[sel],t1[sel]; s=a+TD; E=np.minimum(c,END); k=np.histogram(c[c>s],ed)[0]; ok=E>s; L=np.array([(np.minimum(E[ok],x)-np.minimum(s[ok],x)).sum() for x in ed]); return k,np.diff(L)
for TD in (.25,.6,1.):
  for lo in (30,40):
    ed=np.arange(lo,END,1.5); c=.5*(ed[1:]+ed[:-1]); K=[rate((I>=q[i])&(I<q[i+1]),TD,ed) for i in range(5)]
    for C in (15.,25.,35.):
        def f(p): 
            r=[]
            for i,(k,L) in enumerate(K): mu=L*1e-3*(p[1+i]*np.exp(-(c-30)/p[0])+C); r.append((k-mu)/np.sqrt(mu))
            return np.concatenate(r)
        s=least_squares(f,[30]+[1000]*5); cv=np.linalg.inv(s.jac.T@s.jac)
        if C==25. or (TD==.25): print(f'TD {TD} >= {lo} ms C {C:.0f} Hz: tau {s.x[0]:.2f}+-{cv[0,0]**.5:.2f} chi2 {2*s.cost:.0f}/{5*len(c)-6} rates {np.round(s.x[1:]).astype(int)}')
