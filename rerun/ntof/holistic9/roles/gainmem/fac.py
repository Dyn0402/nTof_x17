"""mm of 12B image per mm of beam: centroid of the fibre path (fast neutrons, 12C(n,p) weight) seen along z (A, C -> x) and along x (D -> z), corrected beam (19.65 m, turned)"""
import json
s=open('../../holistic8/ref7/b12.py').read(); exec(s[:s.index("sh=lambda")]); import os
sh=lambda E:np.interp(E/1e6,[13.6,15,18,20,23,27,32,40,60,100,200],[0,.05,.5,.8,1,.95,.75,.5,.25,.12,.05])
F=prof(19.65,1.36e7,2e8,sh); S=prof(19.65,.0165,.16,lambda E:E**-.5); cm=lambda P:np.array([(P[0]*P[1]).sum(),(P[0]*P[2]).sum()]); dd=beam.to_chamber(*(cm(F)-cm(S)))
def img(dx,dz,ax,az,W0=40.,turn=True):
    H,X,Z=F; X,Z=beam.to_chamber(X,Z) if turn else (X,Z); X=X-(H*X).sum()+dx; Z=Z-(H*Z).sum()+dz; k=H>1e-8; H,X,Z=H[k],X[k],Z[k]; a=np.array([ax,1,az]); a/=np.linalg.norm(a); T=np.zeros(len(X))
    for t in np.arange(-47,60,.2)+.1: w=X*a[0]+t*a[1]+Z*a[2]; r=np.sqrt(np.maximum(X*X+t*t+Z*Z-w*w,0)); T+=((r<np.interp(w,W[:,0],W[:,1],-1,-1))&~(r<np.interp(w,ZA,RA,-1,-1)))*.2
    p=H*T; return p.sum(),(p*X).sum()/p.sum(),(p*Z).sum()/p.sum()
o={}
for nm,(x,z,ax,az) in {'joint fit place':(8.47+dd[0],5.24+dd[1],-.06,.148),'+1.9 x':(10.37+dd[0],5.24+dd[1],-.06,.148),'-1.9 x':(6.57+dd[0],5.24+dd[1],-.06,.148),'+1.7 z':(8.47+dd[0],6.94+dd[1],-.06,.148),'-1.7 z':(8.47+dd[0],3.54+dd[1],-.06,.148)}.items():
    A=img(x,z,ax,az); px,mx=img(x+1,z,ax,az),img(x-1,z,ax,az); pz,mz=img(x,z+1,ax,az),img(x,z-1,ax,az)
    o[nm]=dict(fast=(x,z),image=A[1:],dXdx=(px[1]-mx[1])/2,dZdz=(pz[2]-mz[2])/2,dXdz=(pz[1]-mz[1])/2,dZdx=(px[2]-mx[2])/2,yield_per_mm_x=(px[0]/mx[0]-1)/2,yield_per_mm_z=(pz[0]/mz[0]-1)/2); print(nm,{k:np.round(v,3).tolist() for k,v in o[nm].items()})
json.dump({k:{a:np.round(np.array(b),4).tolist() for a,b in v.items()} for k,v in o.items()},open('factor.json','w'))
