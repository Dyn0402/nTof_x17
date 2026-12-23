import sys,json,os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ.setdefault(k,'1')
import numpy as np
from scipy.optimize import least_squares
R='/home/dylan/PycharmProjects/nTof_x17'; sys.path[:0]=[R,R+'/rerun/model_audit/followups/fa_gas_v_tilt',R+'/rerun/ntof/vt',R+'/rerun/ntof/pass2/gaps']
import colsum,vt_table as V
colsum.T0_GRID,colsum.T_GRID=np.arange(-300.,900.1,5.),np.arange(300.,1500.1,5.)
def tmpl(arm): _,g,t=V.bundle_facts(arm); return g,t
_G={}
def grid(arm,ns=20):
    if (arm,ns) not in _G: _G[arm,ns]=colsum.GridFit(colsum.Kern(*tmpl(arm)),ns)
    return _G[arm,ns]
def med(S): return np.median(S/S.max(1,keepdims=True),0)
def box(S,arm): return grid(arm,S.shape[1]).fit(med(S.astype(float)))   # t0,T,a,b,chi
U=np.arange(-400,2400,5.)
class Shape:
    """q(u)=exp(-(u-t0)/tau) between t0 and t0+T, start smeared 15 ns, end smeared s; conv. with template. y normalised stack."""
    def __init__(s,arm,ns):
        g,t=tmpl(arm); ts=np.arange(ns)*60.; s.H=np.interp(ts[:,None]-U[None],g,t,left=0,right=0)*5
    def model(s,p):
        from scipy.special import erf
        t0,T,k,se=p; q=.5*(1+erf((U-t0)/15/1.414))*.5*(1-erf((U-t0-T)/se/1.414))*np.exp(-np.clip(U-t0,-100,None)*k/1e3); return s.H@q
    def fit(s,y,fixk=None,fixs=None,skip=0):
        def f(p):
            q=[p[0],p[1],p[2] if fixk is None else fixk,p[3] if fixs is None else fixs]; m=s.model(q)[skip:]; a=m@y[skip:]/(m@m); return (y[skip:]-a*m)*100
        b=None
        for T0 in (600,750,900):
            r=least_squares(f,[-50,T0,.3,60],bounds=([-300,200,-3,5],[300,1500,8,400]),x_scale=[20,50,.5,30])
            if b is None or r.cost<b.cost: b=r
        return (*b.x,2*b.cost)   # t0,T,k[1/us],sigma_end,chi2 (1% units)
