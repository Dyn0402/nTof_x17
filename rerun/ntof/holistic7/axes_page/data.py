#!/usr/bin/env python3
"""data.py -- numbers of the axes page -> data.json. Beam from the 19.65 m table (FLUKA axes); aluminium path map of the capsule from role ref6b (ray.py).
The FAST beam is held at the place that the 12B tracks give; the slow beam follows from the fast-slow shift turned by the chosen angle. Captures relative to the Geant4 sample of rounds 4-6."""
import sys,json; import numpy as np, uproot
sys.path[:0]=['/home/dylan/PycharmProjects/nTof_x17','/media/ucla/work/ntof_pass2/holistic6/ref6b']
import ray; from scipy.interpolate import RegularGridInterpolator as RG; from scipy.ndimage import gaussian_filter
T='/media/ucla/work/ntof_pass2/holistic7/ear2_profile_july2021_L19.65.root'; FL='/home/dylan/PycharmProjects/nTof_x17/ear2_beam/data/Final_evaluated_flux_Phase4_EAR2.root'
f=uproot.open(T); b=f['bands'].arrays(library='np'); v,e=uproot.open(FL)['h_flux_ear2'].to_numpy(); ec=np.sqrt(e[1:]*e[:-1]); du=np.log(e[1:]/e[:-1])
def prof(lo0,hi0,pw):
    H=0
    for i,lo,hi in zip(b['band'],b['e_lo'],b['e_hi']):
        m=(ec>max(lo,lo0))&(ec<min(hi,hi0)); w=(v*du*ec**pw)[m].sum()
        if w>0: h,x,z=f[f'prof_{i:03d}'].to_numpy(); h=np.clip(h,0,None); H=H+w*h/h.sum()
    return H/H.sum(),5*(x[1:]+x[:-1])
def turn(x,z,a):
    if a is None: return x,z
    s,c=np.sin(np.radians(a)),np.cos(np.radians(a)); return -(x*s+z*c),x*c-z*s
S,x=prof(.0165,.16,-.5); F,_=prof(1.4e7,1e8,0.); cen=lambda H:(float((H.sum(1)*x).sum()),float((H.sum(0)*x).sum())); cs,cf=cen(S),cen(F); d=(cs[0]-cf[0],cs[1]-cf[1])
print('slow',cs,'fast',cf,'slow - fast',d,'distance',np.hypot(*d))
FAST=(9.9,9.05)                              # fast beam centre - capsule axis (mm), mean of the two joint fits (10.6, 9.0) turned and (9.2, 9.1) old
g,A=ray.almap(-.055,.145); X,Z=np.meshgrid(x,x,indexing='ij'); k=S>1e-7; W=S[k]; XN,ZN=X[k]-cs[0],Z[k]-cs[1]; I=RG((g,g),A,bounds_error=False,fill_value=0.); ref=ray.mean(*ray.almap(-.02,.111)[::-1],10.53,7.86,'id',1.063)
def cap(a,w=1.):
    p,q=turn(XN,ZN,a); dx,dz=turn(*d,a); return float((W*I(np.c_[p*w+FAST[0]+dx*w,q*w+FAST[1]+dz*w])).sum()/ref)
ang=list(range(0,360,5)); out=dict(shift=d,cs=cs,cf=cf,fast=FAST,ang=ang,cap=[cap(a) for a in ang],cap193=[cap(a,1/1.135) for a in ang],old=cap(None),old193=cap(None,1/1.135),turned=cap(141.84),turned193=cap(141.84,1/1.135),c180=cap(321.84))
print({k:v for k,v in out.items() if k not in('ang','cap','cap193')}); print(max(out['cap']),min(out['cap']))
# old use = no turn. In the slider's language: x -> x, z -> z is the turn a with -(x s + z c) = x: a = -90 deg gives x_ch = x, z_ch = z
print('old as angle 270:',cap(270.))
import contourpy
def cont(H):
    q=gaussian_filter(H,1.2); s=np.sort(q.ravel())[::-1]; c=np.cumsum(s); o=[]
    for fr in (.5,.9): l=s[np.searchsorted(c,fr*c[-1])]; P=max(contourpy.contour_generator(x,x,q.T).lines(l),key=len); o.append([[round(float(a),2),round(float(b_),2)] for a,b_ in P[::2]])
    return o
out.update(cont_slow=cont(S),cont_fast=cont(F)); json.dump(out,open('data.json','w'))
