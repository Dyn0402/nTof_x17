"""lowz.py -- the low-energy pairs in windows without protons of the beam runs (constant under the low sample) and beam-off -> w/lowz.npz"""
import sys,numpy as np; from low import *; from base import RUN,W
def z1(r):
    z=np.load(f'/media/dylan/data/x17/holistic2/lifetime/red/lt_{r}.npz'); H=np.zeros((8,len(EL)-1)); ZB=z['ZB']
    if len(ZB)==0: return r,H,0,0
    P=pairs(z['ZP']); d=np.load(f'/media/dylan/data/x17/holistic2/lifetime/ev/{r}.npz')['dtc']; a,g,bar=P[:,3].astype(int),P[:,4].astype(int),P[:,5].astype(int); k=np.abs(P[:,2]-d[a])<HW; b,t,a_,ba,p,w,g_=merge(P[k,0],P[k,1],a[k],g[k],bar[k],P[k,6],P[k,7]); u,n=np.unique(b,return_counts=True); bad=u[n>25]; m=~np.isin(b,bad)&(t<80); H=np.histogram2d((a_*2+ba)[m],E_of(a_,ba,p)[m],[np.arange(9)-.5,EL])[0]; w=W[(W.run==r)&W.b.isin(ZB)&~W.b.isin(bad)]; return r,H,len(ZB)-len(bad),np.nansum(w.i8)
o=[z1(int(r)) for r in RUN]; np.savez('w/lowz.npz',Z=np.array([x[1] for x in o]),n=[x[2] for x in o],i8=[x[3] for x in o]); print(sum(x[2] for x in o),np.round(sum(x[1] for x in o).sum(1)/sum(x[2] for x in o)/.08,2),sum(x[3] for x in o)/sum(x[2] for x in o))
