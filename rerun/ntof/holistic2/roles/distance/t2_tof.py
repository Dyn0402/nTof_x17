"""T2: wall-to-wall distance from the time of flight of cosmic muons, n_TOF beam-off runs 224678-687. t1-t2 = offsets + s*k*T(geometry), k = true/assumed distance (first order)."""
import sys, glob, numpy as np, pandas as pd, uproot, os
import ntof_cosmics.ac_tof_beamoff as M
from scipy.optimize import minimize
from scipy.special import expit
D='/media/ucla/work/ntof_pass2/holistic2/distance/'
def build(p,q):
    f=D+f'cache/tof_{p}{q}.parquet'
    if os.path.exists(f): return pd.read_parquet(f)
    rows=[]
    for r in M.RUNS:
        for fn in sorted(glob.glob(str(M.NTOF/f'run{r}.parts'/'*.root'))):
            t=uproot.open(fn); W={}
            for a in (p,q):
                x=t['WAL'+a].arrays(['BunchNumber','detn','tof','amp','satuflag'],library='np'); m=(x['tof']>M.TOF_MIN)&(x['satuflag']==0); W[a]=M.bars({k:v[m] for k,v in x.items()})
            A,C=W[p],W[q]
            if not len(A) or not len(C): continue
            kC=C[:,0]*1e9+C[:,1]; o=np.argsort(kC); C,kC=C[o],kC[o]; kA=A[:,0]*1e9+A[:,1]
            lo,hi=np.searchsorted(kC,kA-25),np.searchsorted(kC,kA+25)
            for i in np.flatnonzero(hi-lo==1):
                c=C[lo[i]]; rows.append((r,A[i,1],c[1],A[i,2],c[2],A[i,3],c[3],int(A[i,4]),int(c[4])))
    d=pd.DataFrame(rows,columns='ntof_run tA tC aA aC dA dC gA gC'.split()); d.to_parquet(f); return d
def template(Lw,n,N=400000,seed=0):
    """|T| quantiles for muons ~ cos^n(zenith) through both walls (400 x 500 mm; u in [-225,175] on each, mirrored)."""
    r=np.random.default_rng(seed); u1=r.uniform(-225,175,N); u2=-r.uniform(-225,175,N); v1,v2=r.uniform(-250,250,(2,N))
    R2=Lw**2+(u1-u2)**2+(v1-v2)**2; w=(np.abs(v1-v2)/np.sqrt(R2))**n*Lw**2/R2**2
    T=np.sqrt(R2)/299.792; o=np.argsort(T); c=np.cumsum(w[o])/w.sum(); return np.interp((np.arange(200)+.5)/200,c,T[o])
def fit(d,Lw,n,odd):
    x=(d.tA-d.tC).to_numpy(float); X=M.design(d); a,c=M.centred_d(d); dd=c-a; T0=template(Lw,n)
    if odd: X=np.c_[X,a,c]
    def f(p): return M.nll(p[:-1],x,X,dd,T0*p[-1])
    b=None
    for k0 in (.9,1.,1.1):
        p0=np.r_[np.median(x),np.log(.9),-3.5,0,-.4,np.zeros(X.shape[1]),k0]
        r=minimize(f,p0,method='L-BFGS-B',options=dict(maxiter=500)); b=r if b is None or r.fun<b.fun else b
    # profile error on k
    p=b.x; h=.01; g=lambda k: minimize(lambda q:M.nll(q,x,X,dd,T0*k),p[:-1],method='L-BFGS-B').fun
    c2=(g(p[-1]+h)+g(p[-1]-h)-2*b.fun)/h**2; return p[-1],1/np.sqrt(c2),np.exp(p[1]),b.fun
if __name__=='__main__':
    for p,q,Lw in (('A','C',664.),('B','D',663.)):
        d=build(p,q); print(p,q,len(d),flush=True)
        for n in (2.,3.):
            for odd in (0,1):
                k,e,s,l=fit(d,Lw,n,odd); print(f'{p}-{q} cos^{n:.0f} odd={odd}: k={k:.4f}+-{e:.4f} -> wall-wall {k*Lw:.0f}+-{e*Lw:.0f} mm  sigma {s:.2f} ns nll {l:.1f}',flush=True)
        for lab,m in (('first half',d.ntof_run<=224682),('second half',d.ntof_run>224682)):
            k,e,s,l=fit(d[m],Lw,2.,1); print(lab,round(k*Lw),'+-',round(e*Lw))
