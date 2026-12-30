"""pose.py <name> <angle|id> <seed> -- the 12B pose fit (holistic2/geant/pose: same tracks, same Geant4 decays, same errors) repeated with n_TOF's fast profile TURNED into the chamber frame. Only the density used for the new weights is turned; the density that divides out the sample's own beam stays. -> cache/emu_<name>.npz, pose_<name>.csv (offset = PIPE axis; also fast and slow centres)"""
import sys,os,time,pickle; G='/media/ucla/work/ntof_pass2/holistic2/geant/pose'; os.chdir(G); sys.path.insert(0,G); sys.argv,A=sys.argv[:1],sys.argv; nm,ang,sd=A[1],A[2],int(A[3]); ME='/media/ucla/work/ntof_pass2/holistic6/ref6b/'
import numpy as np,pandas as pd; import posefit as PF; F=PF.F
if ang=='id': M=np.eye(2)
else: t=np.radians(141.84+float(ang)); c,s=np.cos(t),np.sin(t); M=np.array([[-s,-c],[c,-s]])      # chamber = M @ ntof
CF=np.array([-3.46,.17]); CS=np.array([-.37,.86])
def D(x,z,wid=1.):
    a=M[0,0]*x+M[1,0]*z; b=M[0,1]*x+M[1,1]*z; mx,mz=-3.18,.22; return F.dens((a-mx)/wid+mx,(b-mz)/wid+mz)/wid**2
PF.Model.dens=lambda s,x,z:D(x,z,s.wid)
def w(s,v,w0,q):
    xc,zc,ax,az,bx,bz=q; R=s.ref; t=v[:,1]-R['y']; x=v[:,0]+xc-R['x']+(ax-R['ax'])*t; z=v[:,2]+zc-R['z']+(az-R['az'])*t; return np.clip(D(x-bx,z-bz,s.wid)*s.wid**2/np.maximum(w0,1e-12),0,8)
PF.Rate.w=w
from emufit import *
f=ME+f'cache/emu_{nm}.npz'
if not os.path.exists(f):
    m=Model('ACDB','p10',1,files=range(0,30),extra=X,seed=sd); r=np.random.default_rng(sd); n=420; P=LO+(HI-LO)*r.random((n,7)); Y=np.zeros((n,4,11)); E=np.zeros((n,4,11)); t=time.time()
    for i,p in enumerate(P):
        m.wid=p[6]; q=(p[0],p[1],p[2],p[3],p[0]+p[4],p[1]+p[5])
        for j,a in enumerate('ACDB'): c=m.curve(a,q); Y[i,j],E[i,j]=c[:,0],c[:,1]
    B=basis(P); K=np.zeros((4,11,B.shape[1])); S=np.zeros((4,11))
    for j in range(4):
        for h in range(11): k=np.isfinite(Y[:,j,h]); c=np.linalg.lstsq(B[k],Y[k,j,h],rcond=None)[0]; z=Y[k,j,h]-B[k]@c; k2=abs(z)<4*np.std(z); c=np.linalg.lstsq(B[k][k2],Y[k,j,h][k2],rcond=None)[0]; K[j,h]=c; S[j,h]=np.std((Y[k,j,h]-B[k]@c)[k2])
    np.savez(f,K=K,S=S,E=np.nanmedian(E,0)); print(nm,'min %.1f'%((time.time()-t)/60),flush=True)
Z=dict(np.load(f)); dat=pickle.load(open('cache/dat.pkl','rb')); R=Rate(); O=[]; f1,s1=M@CF,M@CS; print(nm,'fast centre',f1.round(2),'slow',s1.round(2))
for n,k in (('tracks',dict(wid=1.)),('tracks+rates',dict(wid=1.,rate=R)),('tracks+rates, width free',dict(rate=R)),('rates+tracks ACD',dict(wid=1.,arms='ACD',rate=R))):
    z=fitE(Z,dat,**k); z.update(map=nm,fit=n,fast_dx=z['dx']+f1[0],fast_dz=z['dz']+f1[1],slow_dx=z['dx']+s1[0],slow_dz=z['dz']+s1[1]); O.append(z); line(nm+' '+n,z); print('      fast (%.1f, %.1f) slow (%.1f, %.1f)'%(z['fast_dx'],z['fast_dz'],z['slow_dx'],z['slow_dz']),flush=True)
pd.DataFrame(O).to_csv(ME+f'pose_{nm}.csv',index=False)
