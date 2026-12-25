"""tauX.py -- a second lifetime next to 28Al in the wall singles of windows without protons (28Al fixed at 194.5 s, one constant per run) -> printed scan"""
from al28 import *
X=np.array([.3,.6,1.2,2,3,5,7,10.3,15,20,30,45,70]); y=G.w15.values.astype(float); I28=idx(194.5); b0=fit(y,np.c_[run,I28]); print('28Al only chi2',round(b0[2],1))
for v in('w15','p50'):
    y=G[v].values.astype(float); c0=fit(y,np.c_[run,I28])[2]
    for t in X: b,s,c,q=fit(y,np.c_[run,I28,idx(t)]); print(v,f'tau {t:5.1f} s  A {b[-1]:7.1f}+-{s[-1]:.1f} Hz/pulse  counts per pulse {b[-1]*t:6.0f}  28Al {b[-2]:.2f}  dchi2 {c-c0:.1f}')
