import pandas as pd,numpy as np,itertools,sys
E=pd.read_parquet('../gainmem/env2.parquet'); U=E.u.values; N=len(U)
P=pd.read_parquet('../gainmem/pulses.parquet'); 
gI=np.arange(1784900000,1786400000,60.); I0=np.histogram(P.unix_ts,np.r_[gI,gI[-1]+60],weights=P.intensity_e10)[0]/60/180.   # in units of 1.8e12 p/s
S=pd.read_csv('series.csv'); S=S[S.u>1785.14e6]
KS=(.1,.2,.3,.4,.5,.7,1,1.5,2.5); TS=(1,2,3,4,5,6,8,10,12,16,24,40)
def qhist(I,k,Tr):
    q=np.empty(len(I)); x=0.; r=1/Tr
    for i in range(len(I)):
        a=k*I[i]+r; xi=k*I[i]/a; x=xi+(x-xi)*np.exp(-a/60); q[i]=x
    return q
try:
    import numba; qhist=numba.njit(qhist)
except Exception as e: print('no numba')
def design(q,cols):
    M=[q.cos.values*1.,(~q.cos.values)*1.] if q.cos.nunique()==2 else [np.ones(len(q))]
    return np.c_[tuple(M+[np.interp(q.u,U,E[c]) for c in cols])]
def lsq(M,y,w): 
    c,*_=np.linalg.lstsq(M*w[:,None],y*w,rcond=None); return c,(((y-M@c)*w)**2).sum()
def scan(q,M,I,y=None):
    y=q.r.values if y is None else y; w=1/q.e.values; b=(1e18,)
    for k in KS:
        for t in TS:
            z=np.interp(q.u,gI,qhist(I,k,float(t))); c,x=lsq(np.c_[M,z],y,w)
            if x<b[0]: b=(x,k,t,c)
    return b
import os
if not os.path.exists('Q.npy'):
    np.save('Q.npy',np.array([[qhist(I0,k,float(t)) for t in TS] for k in KS]))
Q=np.load('Q.npy')
def scan(q,M,shift=0,y=None,w=None,ret=False):
    """profile over the grid; the protons are shifted by <shift> hours, circular inside the 14 days"""
    y=q.r.values if y is None else y; w=1/q.e.values if w is None else w; u=q.u.values
    if shift: lo,hi=1785.17e6,1786.36e6; u=lo+(u-lo-shift*3600)%(hi-lo)
    # project out the linear part, then one amplitude per grid point
    W=M*w[:,None]; Uo,_,_=np.linalg.svd(W,full_matrices=False); yy=y*w; yy=yy-Uo@(Uo.T@yy); b=(1e18,)
    for i,k in enumerate(KS):
        for j,t in enumerate(TS):
            z=np.interp(u,gI,Q[i,j])*w; z=z-Uo@(Uo.T@z); s=z@z; a=(z@yy)/s; x=yy@yy-a*a*s
            if x<b[0]: b=(x,k,t,-a,s**-.5)
    return b
