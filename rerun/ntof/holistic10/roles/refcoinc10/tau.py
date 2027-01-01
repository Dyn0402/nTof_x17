"""tau.py -- decay time of late tags and of their partners (cosmic rate fixed from beam-off runs)"""
from lib10 import *; import json; from scipy.optimize import minimize; cj=json.load(open('cos.json')); E=np.arange(26,79.1,3.53); n=np.zeros(len(E)-1); y=np.zeros((4,len(E)-1)); nb=0; hi=np.zeros(len(E)-1); yh=np.zeros((2,len(E)-1))
import os
for r in(224570,224600):
    if not os.path.exists(f'run/x_{r}.npz'): continue
    z=np.load(f'run/x_{r}.npz'); nb+=json.load(open(f'beam_{r}.json'))['nL']; t=z['t']; n+=np.histogram(t,E)[0]; on=np.abs(z['x'])<W; of=(np.abs(z['x'])>70)&(np.abs(z['x'])<310)
    for k in range(4): y[k]+=np.histogram(t[z['i'][on&(z['k']==k)]],E)[0]-F*np.histogram(t[z['i'][of&(z['k']==k)]],E)[0]
live=nb*np.diff(E)*1e-3; print('bunches',nb)
def fit(v,c,nm,ref=None):
    f=lambda p:p[0]*p[1]*(np.exp(-(E[:-1]-26)/p[1])-np.exp(-(E[1:]-26)/p[1]))+c; L=lambda p:(f(p)-v*np.log(np.maximum(f(p),1e-9))).sum() if p[1]>1 and p[0]>0 else 1e12; s=minimize(L,[v[0]/3.,29.],method='Nelder-Mead',options=dict(xatol=1e-4,fatol=1e-4,maxiter=9999)); 
    for d in np.arange(.05,40,.05):
        q=minimize(lambda a:L([a[0],s.x[1]+d]),[s.x[0]],method='Nelder-Mead').fun
        if q-s.fun>.5: break
    chi=((v-f(s.x))**2/np.maximum(f(s.x),1)).sum(); N29=minimize(lambda a:L([a[0],29.14]),[s.x[0]],method='Nelder-Mead'); print(f'{nm:10s} counts {v.sum():.0f} cosmic {c.sum():.0f} tau {s.x[1]:.1f}+{d:.1f} ms chi2 {chi:.1f}/{len(v)-2}, 29.14 ms worse by {2*(N29.fun-s.fun):.1f}',*([f' per 100 falling tags {100*(v-c).sum()/ref:.2f}+-{100*v.sum()**.5/ref:.2f}'] if ref else [])); return (v-c).sum()
N=fit(n,cj['tags']/cj['live']*live,'tags')
for k in range(4): fit(y[k],cj['part'][k]/cj['live']*live,KN[k],N)
fit(y.sum(0),sum(cj['part'])/cj['live']*live,'all',N)
