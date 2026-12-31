"""zlow.py -- low-energy pairs per window without protons (as lowz.py) per bar, for beam runs and beam-off runs -> zlow.npz"""
import sys,os,numpy as np; W0='/media/ucla/work/ntof_pass2/holistic4/halflife/'; sys.path[:0]=[W0,W0+'r2']; cw=os.getcwd(); os.chdir(W0+'r2'); import base; os.chdir('/media/ucla/work/ntof_pass2/holistic2/lifetime'); from low import *; os.chdir(cw); from base import RUN,W,off
from concurrent.futures import ProcessPoolExecutor as PX
def z1(r):
    z=np.load(f'/media/dylan/data/x17/holistic2/lifetime/red/lt_{r}.npz'); ZB=np.unique(z['ZB'])
    if len(ZB)==0: return None
    P=pairs(z['ZP']); 
    try: d=np.load(f'/media/dylan/data/x17/holistic2/lifetime/ev/{r}.npz')['dtc']
    except KeyError: d=DT
    a,g,bar=P[:,3].astype(int),P[:,4].astype(int),P[:,5].astype(int); k=np.abs(P[:,2]-d[a])<HW; b,t,a_,ba,p,w,g_=merge(P[k,0],P[k,1],a[k],g[k],bar[k],P[k,6],P[k,7]); m=t<80; E=E_of(a_,ba,p); j=np.searchsorted(ZB,b)
    H=np.zeros((len(ZB),8,2),'i4'); top=np.array([2.6,2.6]+[2.3]*6)[a_*2+ba]; np.add.at(H[...,0],(j[m],(a_*2+ba)[m]),((E>=1.)&(E<top))[m]); np.add.at(H[...,1],(j[m],(a_*2+ba)[m]),((E>=3.3)&(E<7.5))[m]); return np.full(len(ZB),r),ZB,H,np.bincount(j[m],minlength=len(ZB))
if __name__=='__main__':
    R=sorted(set(RUN.tolist())|set(off.run.unique().tolist()))
    with PX(2) as P: o=[x for x in P.map(z1,R) if x]
    np.savez('zlow.npz',run=np.concatenate([x[0] for x in o]),b=np.concatenate([x[1] for x in o]),H=np.concatenate([x[2] for x in o]),n=np.concatenate([x[3] for x in o])); print('done',sum(len(x[0]) for x in o))
