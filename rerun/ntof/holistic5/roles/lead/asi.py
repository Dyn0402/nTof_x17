"""asi.py -- expected separation (Asimov) of lead / no lead from the no-target pulses 50 us - 20 ms in four energy classes. Truth = beam + ft x edge(lead). Fit = s x beam + f x edge(no lead). Error = Geant4 counting + relative model error (per bin), data error negligible"""
import numpy as np,pandas as pd
R=pd.read_csv('early_mc.csv'); g=lambda s:R[(R.src==s)&(R.t0>=50)].sort_values(['cls','t0'])
b,L,N=[g(s) for s in('beam','edge lead','edge nolead')]; cl=b.cls.values
from scipy.optimize import least_squares
def sep(T,TE,M,ME,ft,sys,fp,sp,sel):
    t=b.n.values+ft*T.n.values; ev=(b.e.values**2+(ft*TE)**2)
    def r(p): m=p[0]*b.n.values+p[1]*M.n.values; e=np.sqrt((p[0]*b.e.values)**2+(p[1]*ME)**2+(sys*t)**2); return np.r_[((t-m)/e)[sel],(p[0]-1)/sp,(np.log(p[1]/1.)/fp)]
    q=least_squares(r,[1,ft],bounds=([.1,.01],[10,100])); return 2*q.cost,q.x
for nm,sel in {'all classes 50us-20ms':np.ones(len(cl),bool),'50us-2ms':b.t0.values<2000,'hard only':cl=='hard 3-7','soft+hard':np.isin(cl,['hard 3-7','soft 1-1.75'])}.items():
    for sys in(.1,.2):
        for fp,l in((np.log(1.3),'edge size known to 30 %'),(np.log(2),'factor 2'),(np.log(100),'free')):
            c,x=sep(L,L.e.values,N,N.e.values,1.,sys,fp,.1,sel); c2,x2=sep(N,N.e.values,L,L.e.values,1.,sys,fp,.1,sel); print(f'{nm:24s} model error {sys:.1f} {l:24s} truth lead: chi2 of no-lead {c:6.1f} (s,f {x.round(2)}) | truth no lead: chi2 of lead {c2:6.1f} ({x2.round(2)})')
