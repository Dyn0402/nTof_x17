"""ray.py -- own ray trace: aluminium path of the slow beam (nTOF profile, 16-160 meV, turned into the chamber frame or not) in the published capsule at the adopted pose, against the place of the beam. Shape of the liner taken from beam.py (earlytrk) = Geant4's; tracing is mine. path(slow centre relative to the capsule axis at y=-35). -> ray.csv, ray_grid.npz"""
import numpy as np,pandas as pd,sys; from shift import prof,turn
ZA=np.r_[-35,-34,-33,-31,-29,-27,-25,-23,-21,-20,-15,-5,5,15,20,21,23,25,27,29,31,33,35,37,39,40,45,50,51.]; RA=np.r_[0,3.803,5.287,7.206,8.48,9.375,9.994,10.386,10.6,10.6,10.6,10.6,10.6,10.6,10.6,10.6,10.386,9.994,9.375,8.48,7.206,5.747,4.708,4.015,3.621,3.5,3.5,3.5,3.5]*11.3/10.6
ZG=np.r_[-29.5,-28,-26,-24,-22,-20,-15,-5,5,15,20,22,24,26,28,30,32,34,36,38,40,44,50.7]; RG=np.r_[.001,6,8,9.165,9.798,10,10,10,10,10,10,9.798,9.165,8,6.299,4.842,3.66,2.711,1.967,1.41,1.026,.75,.75]*1.08
H,xc=prof(.0165,.16,-.5); X,Z=np.meshgrid(xc,xc,indexing='ij'); W=H.ravel(); k=W>1e-7; W=W[k]; XN,ZN=X.ravel()[k],Z.ravel()[k]
def almap(ax,az,S=np.arange(-40,56,.25)):
    """aluminium in front of / without gas shadow per vertical ray at (dx, dz) from the capsule axis at the centre height; the gas is black"""
    g=np.arange(-20,20.1,.5); GX,GZ=np.meshgrid(g,g,indexing='ij'); a=np.array([ax,1,az]); a=a/np.linalg.norm(a); T=np.zeros(GX.shape); dead=np.zeros(GX.shape,bool); C=[]
    for t in S:
        w=GX*a[0]+t*a[1]+GZ*a[2]; r=np.sqrt(np.maximum(GX**2+t*t+GZ**2-w*w,0)); A=r<np.interp(w,ZA,RA,-1,-1); G=r<np.interp(w,ZG,RG,-1,-1); dead|=G; m=A&~dead; T+=m*.25; 
    return g,T
from scipy.interpolate import RegularGridInterpolator as RG_
def mean(T,g,dx,dz,mode,wid=1.):   # dx, dz = slow CENTROID relative to the capsule axis
    a,b=(XN,ZN) if mode=='id' else turn(XN,ZN,float(mode)); a=a-(W*a).sum()/W.sum(); b=b-(W*b).sum()/W.sum(); f=RG_((g,g),T,bounds_error=False,fill_value=0.); return (W*f(np.c_[a*wid+dx,b*wid+dz])).sum()/W.sum()
if __name__=='__main__':
    g,T=almap(-.02,.111); print('sum of T',T.sum()*.25*2.7e-3,'g'); ref=mean(T,g,10.9-.37,7+.86,'id'); O=[]
    for n,dx,dz,m in (('Geant4 as run (10.53, 7.86)',10.53,7.86,'id'),('earlytrk ray (10.9, 7.0)',10.9,7.,'id'),('same fast place, turned map',10.9-3.46-1.37,7.17-2.86,'0'),('same, turned by 180 more',10.9-3.46+1.37,7.17+2.86,'180'),('room runs (10,4.5) id',9.63,5.36,'id'),('adopted fast, no shift',7.44,7.17,'0')): O.append((n,dx,dz,mean(T,g,dx,dz,m),mean(T,g,dx,dz,m)/ref))
    O=pd.DataFrame(O,columns='case slow_dx slow_dz mm rel'.split()); O.to_csv('ray.csv',index=False); print(O.round(3).to_string())
    q=np.arange(-2,18.1,1.); np.savez('ray_grid.npz',q=q,R=np.array([[mean(T,g,x,z,'0')/ref for z in q] for x in q]),ref=ref)
    for w in (.9,1.1): print('width',w,mean(T,g,6.07,4.31,'0',w)/mean(T,g,6.07,4.31,'0'))
