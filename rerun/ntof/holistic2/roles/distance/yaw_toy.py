"""yaw_toy.py -- chamber A turned by psi about the vertical, analysed as if it were not. Angle map refitted on A-C lines (tilt + scale, no position noise). What is left?"""
import numpy as np
rng=np.random.default_rng(1); n=200000; W=239.6
def run(psi,dx=0):
    c,s=np.cos(psi),np.sin(psi); cA=np.array([dx,W])
    def meas(p,t):      # line x=p+t*w ; plane of A through (dx,W) turned by psi
        # point cA+u*(c,-s): p+t*(W-u s)=dx+u c
        u=(p+t*W-dx)/(c+t*s); return u,np.tan(np.arctan(t)+psi)
    xC=rng.uniform(-180,180,n); xA=rng.uniform(-180,180,n); t=(xA-xC)/(2*W); p=xC+t*W; u,tm=meas(p,t); k=(abs(u)<180)&(abs(t)<.5)
    ref=(u+0-xC)/(2*W); P=np.polyfit(ref[k],tm[k],1)
    # local map: tilt as a smooth function of u (cubic), scale constant
    X=np.c_[np.ones(k.sum()),u[k]/200,(u[k]/200)**2,ref[k],ref[k]*u[k]/200]; q=np.linalg.lstsq(X,tm[k],rcond=None)[0]
    x0=rng.normal(0,5,n); t=rng.uniform(-.5,.5,n); u,tm=meas(x0,t); g=abs(u)<180; tc=(tm-q[0]-q[1]*u/200-q[2]*(u/200)**2)/(q[3]+q[4]*u/200)
    d=(np.arctan(tc)-np.arctan(t))[g]*1e3; x=(u-tc*W-x0)[g]; raw=(np.arctan(tm)-np.arctan(t))[g]*1e3
    print(f'psi {psi*1e3:4.1f} mrad, sideways {dx} mm: direction error without map {raw.mean():5.2f}, with map mean {d.mean():5.2f} rms {d.std():.2f} mrad; image of the axis {x.mean():5.2f} mm rms {x.std():.2f}')
for a in ((.005,0),(.01,0),(0,1.),(.005,1.)): run(*a)
