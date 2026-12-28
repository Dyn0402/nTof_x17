"""lib2.py -- pairs, line geometry, weights: shared by data and simulation.  x, y at the mesh [mm] with the capsule axis at x - 239.6 tanx = const; depth = distance from the plane of the pipe axis (mesh at 239.6)."""
import numpy as np,pandas as pd,json; S='/media/ucla/work/ntof_pass2/holistic3/second/'; W2='/media/ucla/work/ntof_pass2/'; ZM=239.6; G4={'A':2,'C':3}
SB=np.array([0,12,24,40,60,80,120,180,400.])
VX=['q','tx','ty','x','y']
def geo(p,c0,c1):
    """p: x1,y1,tx1,ty1,.. (1 = more charge).  adds sep, depth z of the closest approach, miss there, pointing misses at the capsule plane about (c0,c1)"""
    dx,dy,dtx,dty=p.x2-p.x1,p.y2-p.y1,p.tx2-p.tx1,p.ty2-p.ty1; p=p.copy(); d2=np.maximum(dtx**2+dty**2,1e-8); zz=-(dx*dtx+dy*dty)/d2
    p['sep']=np.maximum(abs(dx),abs(dy)); p['z']=ZM+zz; p['miss']=np.hypot(dx+dtx*zz,dy+dty*zz); p['dtan']=np.sqrt(d2)
    for i in '12': p['px'+i]=p['x'+i]-ZM*p['tx'+i]-c0; p['py'+i]=p['y'+i]-ZM*p['ty'+i]-c1
    p['tm2']=np.maximum(abs(p.tx2),abs(p.ty2)); p['g1']=np.floor((p.x1+p.tx1*91.4+200)/100).clip(0,3); p['g2']=np.floor((p.x2+p.tx2*91.4+200)/100).clip(0,3); return p
def f3(p,n=3):
    p=np.clip(np.asarray(p,float),0,None); s=p.sum(); return np.nan if s<=0 else np.convolve(p,np.ones(n),'full')[n-1:].max()/s
