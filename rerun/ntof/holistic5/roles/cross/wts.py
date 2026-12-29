"""wts.py -- weights of the simulated crossing electrons: births flat in height, classes by carbon mass (or factors), late = 12B, early = 12B part + photon part."""
import numpy as np,pandas as pd,json
CW=dict(pl=1.,wa=.25/.452,li=2.164/1.62,ls=.827/.624); PT=dict(pl='plastic',wa='wall',li='liquid',ls='lsvessel'); P2='/media/ucla/work/ntof_pass2/holistic4/pairs2/'
def flat(cls,by):
    fl=np.ones(len(cls))
    for c,n in PT.items():
        y=pd.read_csv(f'{P2}pts_{n}.csv').y_mm.to_numpy(); m=(cls==c); h=150 if c=='pl' else 250
        if c in('pl','wa'): e=np.linspace(-h,h,16); hh=np.histogram(y,e)[0]; fl[m]=(1/15/(np.maximum(hh,1)/hh.sum()))[np.clip(np.digitize(by[m],e)-1,0,14)]
        else: fl[m]=np.exp(-.005*by[m])/np.exp(-.005*y).mean()
    return fl
def spec(T,f12): s=lambda t:np.sqrt(t*t+2*t*.511)*(t+.511)*(13.369-t)**2; t=np.linspace(3.5,13.369,2000); n=np.trapezoid(s(t),t); return f12+(1-f12)*np.where(T<7.7,(1/4.2)/(s(T)/n),0)
def shr(a,s,G,R):
    if s is None: return a
    s=np.maximum(np.asarray(s,float),0); s=s/s.sum(); t=np.array([a[R&(G==k)].sum() for k in range(3)]); return a*(s/t)[G]
def weights(S,fac=(1,1,1),facg=None,height=True,shares=None,sharesg=None,fr=None):
    """late, early (8-26), 8-12, 12-26 ms. fac: plastic, wall, liquid+vessel relative to carbon, 12B; facg: the same for the photon part; fr: photon share at 8-12, 12-26 ms and 8-26 (of the 20-200 mm lines)"""
    cls=S.cls.to_numpy(); cw=np.array([CW[c] for c in cls]); G=np.where(cls=='pl',0,np.where(cls=='wa',1,2)); q=lambda f:np.asarray(f,float)[G]; T=S['T'].to_numpy(); b=S.w0.to_numpy()*cw*(flat(cls,S.by.to_numpy()) if height else 1.)
    R=((S.vax>=20)&(S.vax<200)&(S.open>129.1)&(S.doca<20)&(S.vy.abs()<45)).to_numpy(); a=b*q(fac); a=a/a[R].sum(); g=b*q(fac if facg is None else facg)*spec(T,0.); g=g/g[R].sum(); a=shr(a,shares,G,R); g=shr(g,sharesg,G,R); o={'26-76':a}
    for k,f in zip(('8-12','12-26','8-26'),fr): o[k]=(1-f)*a+f*g
    return o
