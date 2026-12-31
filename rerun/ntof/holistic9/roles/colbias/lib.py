import numpy as np,pandas as pd
from scipy.optimize import minimize
def r68(x): x=np.asarray(x); x=x[np.isfinite(x)]; return (np.quantile(x,.84)-np.quantile(x,.16))/2
def gfit(x,H,ntail=False):
    """Gaussian + flat inside +-H, unbinned: mean, sigma, background share, error of sigma"""
    x=np.asarray(x,float); x=x[np.isfinite(x)]; m=np.median(x); x=x[abs(x-m)<H]-m
    from math import sqrt,pi
    def nll(p): s=np.exp(p[1]); f=1/(1+np.exp(-p[2])); return -np.log((1-f)*np.exp(-.5*((x-p[0])/s)**2)/s/sqrt(2*pi)+f/2/H).sum()
    r=minimize(nll,[0,np.log(r68(x)),-3],method='Nelder-Mead',options=dict(xatol=1e-4,fatol=1e-3,maxiter=2000)); s=np.exp(r.x[1]); f=1/(1+np.exp(-r.x[2]))
    return m+r.x[0],s,f,s/np.sqrt(2*len(x)*(1-f)) if len(x) else np.nan
ZM=239.6-14.5   # middle of the gap, from the axis
def pairs(d):
    """events with exactly one gated A and one gated C track -> residuals [mrad] of each chamber against the line of the two mid-gap points, global frame"""
    g=d[d.gated.fillna(False).astype(bool)].copy(); n=g.groupby(['run','subrun','event_id','arm']).track_id.transform('size'); g=g[n==1]
    g['sx']=g.d_x/g.d_z; g['sy']=g.d_y/g.d_z; z=np.where(g.arm=='A',ZM,-ZM); g['xm']=g.p0_x+g.sx*(z-g.p0_z); g['ym']=g.p0_y+g.sy*(z-g.p0_z)
    k=['run','subrun','event_id']; p=g[g.arm=='A'].merge(g[g.arm=='C'],on=k,suffixes=('A','C')); L=2*ZM
    p['lx']=(p.xmA-p.xmC)/L; p['ly']=(p.ymA-p.ymC)/L; p['x0']=(p.xmA+p.xmC)/2; p['y0']=(p.ymA+p.ymC)/2
    for a in 'AC':
        p['rx'+a]=1e3*(p['sx'+a]-p.lx); p['ry'+a]=1e3*(p['sy'+a]-p.ly)
    return p
