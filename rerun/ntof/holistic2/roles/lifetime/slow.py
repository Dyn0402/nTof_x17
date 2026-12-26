"""slow.py -- activity in windows without protons. Counts per 80 ms window, Poisson regression on activity indices (sum of earlier pulses, 7e12 protons = 1, times exp(-dt/tau)); half-lives free where possible.
Pulses of ALL reduced beam runs are one list, so beam-off runs right after beam show the decay."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np,glob,pandas as pd,sys; from singles import EP,EW
T8,T16,T28=1.2100,10.286,194.33
def load():
    pl=[np.load(f) for f in sorted(glob.glob('sing/pulses_*.npz'))]; t=np.concatenate([p['t'] for p in pl]); q=np.concatenate([p['q'] for p in pl]); o=np.argsort(t); span=np.array(sorted((float(p['t0']),float(p['t1'])) for p in pl)); W=[]
    for f in sorted(glob.glob('sing/2*.npz')):
        z=np.load(f); k=z['t']>1e6; n=k.sum(); W.append(dict(run=np.full(n,int(f[5:11])),t=z['t'][k],SP=z['SP'][k],SW=z['SW'][k],nt=z['nt'][k],nh=z['nh'][k],on=np.full(n,bool(z['on']))))
    W={k:np.concatenate([w[k] for w in W]) for k in W[0]}; return t[o],q[o],span,W
def index(tw,t,q,tau,mem=0):
    """sum of q exp(-dt/tau) over the pulses more than 0.3 s before tw (recursion, O(N))"""
    import math
    S=np.empty(len(t)); v=0.; tl=t[0]
    for i,(x,y) in enumerate(zip(t.tolist(),q.tolist())): v=v*math.exp(-(x-tl)/tau)+y; tl=x; S[i]=v
    j=np.searchsorted(t,tw-.3)-1; return np.where(j>=0,S[np.maximum(j,0)]*np.exp(-np.minimum((tw-t[np.maximum(j,0)])/tau,700)),0)
def gap(tw,t): j=np.searchsorted(t,tw-.3); return np.where(j>0,tw-t[np.maximum(j-1,0)],np.nan)
def pois(y,X,live=.08):
    """Poisson regression y ~ live*X@b ; returns b, error (scaled with sqrt(chi2/dof) if > 1), deviance, chi2/dof"""
    X=X*live; w=np.maximum(y.mean(),.01)+0*y.astype(float)
    for _ in range(25): C=np.linalg.pinv((X/w[:,None]).T@X); b=C@((X/w[:,None]).T@y); w=np.maximum(X@b,1e-3)
    c=((y-w)**2/w).sum()/(len(y)-X.shape[1]); dev=2*(w-y+np.where(y>0,y*np.log(np.maximum(y,1e-9)/w),0)).sum(); return b,np.sqrt(np.diag(C)*max(c,1)),dev,c

def poisg(y,G,X,live=.08,it=8):
    """Poisson regression with one constant per group G (int ids), profiled by weighted de-meaning: y ~ live*(c_G + X@b); returns b, err, deviance, chi2/dof, c"""
    n=G.max()+1; y=y.astype(float); X=X.reshape(len(y),-1); c=np.bincount(G,y,n)/np.maximum(np.bincount(G,minlength=n),1); w=np.maximum(c[G],1e-3)
    for _ in range(it):
        W=1/w; sw=np.bincount(G,W,n); m=lambda v:(np.bincount(G,W*v,n)/np.maximum(sw,1e-30)); Xm=np.stack([m(X[:,k]) for k in range(X.shape[1])],1); ym=m(y); Xd=(X-Xm[G])*live; yd=y-ym[G]; C=np.linalg.pinv((Xd*W[:,None]).T@Xd); b=C@((Xd*W[:,None]).T@yd); w=np.maximum(ym[G]+Xd@b,1e-3)
    c2=((y-w)**2/w).sum()/(len(y)-n-X.shape[1]); dev=2*(w-y+np.where(y>0,y*np.log(np.maximum(y,1e-9)/w),0)).sum(); return b,np.sqrt(np.diag(C)*max(c2,1)),dev,c2,(ym-Xm@b*live)/live
