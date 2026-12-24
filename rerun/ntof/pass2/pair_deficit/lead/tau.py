"""lead's own lifetime check: per 0.5 ms bin, probability that a bunch that is LIVE at the bin start (no trigger in the previous 1 ms) triggers in the next 0.5 ms -> rate = -ln(1-p)/0.5 ms.
Immune to dead time by construction.  Fits: exp + constant (free / beam-off value), and power law + constant."""
import numpy as np
from scipy.optimize import least_squares
A=np.load('../team/data/clock_pairs.npz')['A'].astype(float); t=A[:,0]; b=np.cumsum(np.r_[True,np.diff(t)<0])-1; nb=b[-1]+1; w=.5; ed=np.arange(0,75+w/2,w); nT=len(ed)-1
k=np.floor(t/w).astype(int); ok=(k>=0)&(k<nT)
def run(cls):
    H=np.zeros((nb,nT),bool); H[b[ok],k[ok]]=True
    # last trigger before each bin start must be > 1 ms ago: the two preceding bins empty
    live=np.zeros((nb,nT),bool); live[:,2:]=~H[:,1:-1]&~H[:,:-2]
    return [( (live[c]&H[c]).sum(0), live[c].sum(0)) for c in cls]
early=np.bincount(b,(t>3)&(t<20),minlength=nb); q=np.quantile(early,[0,.33,.67,1]); q[-1]+=1
D=run([(early>=q[i])&(early<q[i+1]) for i in range(3)]); c=.5*(ed[1:]+ed[:-1])
def fit(lo,model,C=None):
    s=(c>lo)&(c<74.4)
    def res(p):
        r=[]
        for i,(n,L) in enumerate(D):
            sh=np.exp(-(c[s]-30)/p[0]) if model=='exp' else (c[s]/30)**-p[0]
            R=np.abs(p[2+i])*sh+(abs(p[1]) if C is None else C); P=1-np.exp(-R*w*1e-3); m=L[s]*P; r.append((n[s]-m)/np.sqrt(m*(1-P)))
        return np.concatenate(r)
    o=least_squares(res,[25. if model=='exp' else 2.,20.]+[300.]*3,x_scale=[10,10,100,100,100]); J=o.jac; J=J if C is None else np.delete(J,1,1); cv=np.linalg.pinv(J.T@J)
    print(f'{model} >= {lo} ms, const {"free" if C is None else C} Hz: par {o.x[0]:.2f} +- {cv[0,0]**.5:.2f}  const {abs(o.x[1]) if C is None else C:.0f}  rates@30 {np.round(np.abs(o.x[2:])).astype(int)} Hz  chi2 {2*o.cost:.0f}/{3*s.sum()-4-(C is None)}')
print('bunches',nb)
for lo in (25,30,40):
    for m in ('exp','pow'):
        for C in (None,)+((15.,25.,35.) if m=='exp' else (0.,25.)): fit(lo,m,C)
