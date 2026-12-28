"""toa.py -- my own time-of-flight test. (1) model-free peak times; (2) blind element scan; (3) height H with length spread d=v*t-y from the FLUKA dump."""
import numpy as np,glob,sys,re,os
from br_en import rd,G
C=299.792458; M=939.565e6
vel=lambda E:C*np.sqrt(1-1/(1+E/M)**2)
DT=np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('vx','<f4'),('vy','<f4'),('vz','<f4'),('E','<f4'),('t','<f4'),('w','<f4'),('ij','i1'),('pad','V3')])
_s=np.fromfile('../flight/ps/EAR2.bin',DT); _s=_s[_s['ij']==8]; _u=_s['vy']/np.sqrt(_s['vx']**2+_s['vy']**2+_s['vz']**2); _s=_s[_u>.9]; EK=_s['E'].astype(float)*1e9; DD=vel(EK)*_s['t']*1e6-_s['y']/100; WW=_s['w'].astype(float)
def spread(E,b=.01):
    q=(EK>E/1.6)&(EK<E*1.6); h,e=np.histogram(DD[q],np.arange(-.35,2.,b),weights=WW[q]); return (e[1:]+e[:-1])/2,h/h.sum()
LT=np.arange(np.log(20),np.log(600),2.5e-4)          # ln t[us]
def load(run,trees,a0=0):
    H=0
    for t in trees:
        z=np.load(f'h_{run}_{t}.npz'); H=H+z['H'][:,a0:].sum(1); TE=z['TE']/1e3
    return H,TE
def sig(name,H,t0,T,A,Tk=300.):
    """capture yield (thin) x flux~1/E^0.95... per ln t at times T [us] for a source at height H"""
    if name not in _x:
        E,s=rd(name); g=np.exp(np.arange(np.log(5),np.log(2000),2e-4)); y=np.interp(g,E,s); d=np.sqrt(4*g*.0253/A)/g/2e-4/np.sqrt(2)*1.0
        # Doppler: width Delta=sqrt(4 E kT/A); sigma=Delta/sqrt2
        o=np.zeros_like(y); 
        for i0 in range(0,len(g),1500):
            k=max(d[min(i0+750,len(g)-1)],.3); w=int(5*k)+2; ker=np.exp(-.5*(np.arange(-w,w+1)/k)**2); ker/=ker.sum(); a,b=max(0,i0-w),min(len(g),i0+1500+w); o[i0:i0+1500]=np.convolve(y[a:b],ker,'same')[i0-a:i0-a+min(1500,len(g)-i0)]
        _x[name]=(g,o)
    g,o=_x[name]; r=0
    for lo,hi in ((5,25),(25,45),(45,80),(80,160),(160,280),(280,500),(500,2000)):
        if (lo,hi) not in _sp: _sp[lo,hi]=spread(np.sqrt(lo*hi))
        d,p=_sp[lo,hi]; k=p>2e-4; v=(H+d[k])[:,None]/(T[None]-t0+H/C); E=M*(1/np.sqrt(1-(v/C)**2)-1); w=(E>=lo)&(E<hi); r=r+(p[k][:,None]*np.interp(E,g,o)*w).sum(0)
    return r
_x={};_sp={}
