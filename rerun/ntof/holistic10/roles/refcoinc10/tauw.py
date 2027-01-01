"""tauw.py -- decay of late tags with / without a pulse in the own wall, cosmic rate fixed"""
from lib10 import *; from scipy.optimize import minimize
E=np.arange(26,79.1,3.53); H=np.zeros((2,len(E)-1)); nb=0
def own(d,T,ct):
    C=d['C'].astype(int); o=np.zeros(len(T),int)
    for a in range(4): q=d['K'][(C>=8)&((C-8)//4==a)&(d['E']>.15)]; m=np.flatnonzero(ct//2==a); o[m]=np.searchsorted(q,d['K'][T[m]]+40)>np.searchsorted(q,d['K'][T[m]]-40)
    return o
for r in(224570,224600): d=load(r); T=np.flatnonzero((d['C']<8)&(d['E']>3)&(d['E']<7)&(d['T']>26)&(d['T']<79)); w=own(d,T,d['C'][T].astype(int)); nb+=int(d['nL']); [np.add(H[a],np.histogram(d['T'][T][w==a],E)[0],out=H[a]) for a in(0,1)]
rate=18.52*np.array([.256,.744])
for a in(0,1):
    c=rate[a]*nb*np.diff(E)*1e-3
    for lo in(0,4): 
        e0,e1,v,cc=E[lo:-1],E[lo+1:],H[a][lo:],c[lo:]; f=lambda p:p[0]*p[1]*(np.exp(-(e0-26)/p[1])-np.exp(-(e1-26)/p[1]))+cc; s=minimize(lambda p:(f(p)-v*np.log(np.maximum(f(p),1e-9))).sum() if p[1]>1 and p[0]>0 else 1e12,[v[0]/3,25.],method='Nelder-Mead',options=dict(maxiter=9999,xatol=1e-4,fatol=1e-4)); print('own wall' if a else 'no wall ','from %.0f ms'%e0[0],'tags %.0f cosmic %.0f tau %.1f chi2 %.0f/%d'%(v.sum(),cc.sum(),s.x[1],((v-f(s.x))**2/f(s.x)).sum(),len(v)-2))
