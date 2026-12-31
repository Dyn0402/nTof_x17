"""independent check: single-scattering Monte Carlo (screened Rutherford, Moliere screening, Z(Z+1)), no Geant4. Small angles, 30 mm Ar/iC4H10 95/5, 1.703 mg/cm3."""
import numpy as np
rng=np.random.default_rng(5); me=.511; al=1/137.036; NA=6.022e23
rho=1.703e-3; wAr=.95*1.662/1.703; wI=1-wAr; el=[(18,39.95,wAr),(6,12.011,wI*48.044/58.12),(1,1.008,wI*10.08/58.12)]
zg=np.linspace(0,30,61); zc=zg-15; N=40000
from numpy import log
for T in (2,3,4,6,8,12,16):
    p=np.sqrt(T*(T+2*me)); b=p/(T+me); X=np.zeros((N,61)); tot=0; TH=np.zeros(N)
    for Z,A,w in el:
        chi0=al*Z**(1/3)/.885*me/p; ca=chi0*np.sqrt(1.13+3.76*(al*Z/b)**2)        # Moliere screening angle
        nd=rho*w/A*NA*3.0                                                   # atoms/cm2
        s=4*np.pi*Z*(Z+1)*(2.818e-13*me/(p*b))**2/ca**2                      # int 4 Z^2 r^2.. 2pi th dth/(th^2+ca^2)^2
        mu=nd*s; tot+=mu; n=rng.poisson(mu,N); i=np.repeat(np.arange(N),n); u=rng.random(len(i)); th=ca*np.sqrt(u/(1-u)); th=np.minimum(th,1.); ph=rng.random(len(i))*2*np.pi; z=rng.random(len(i))*30; tx=th*np.cos(ph)
        TH+=np.bincount(i,tx,N)
        for k in range(61): X[:,k]+=np.bincount(i,tx*np.maximum(zg[k]-z,0),N)
    sl=X@zc/(zc@zc); R=X-X.mean(1)[:,None]-sl[:,None]*zc; d=np.sqrt((R**2).mean(1)); mx=abs(R).max(1); q=lambda a:np.degrees(np.quantile(abs(a),.68))
    print(f'{T:2d} MeV collisions {tot:.1f}: rmsdev median {np.median(d):.4f} mean {d.mean():.4f}; rmsdev>.12 {100*np.mean(d>.12):.2f}% >.3 {100*np.mean(d>.3):.2f}% ; max>.78 {100*np.mean(mx>.78):.2f}% ; exit s68 {q(TH):.2f} fit s68 {q(sl):.2f}')
