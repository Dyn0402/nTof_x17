"""silifit.py -- height of the silicon monitor above the target centre from the dips of Al and Mn in the beam (campaign sum)"""
import numpy as np,rf,sys
from scipy.optimize import least_squares
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
z=np.load('d/sili_a.npz');TE=z['TE']/1e3;H4=z['H']
D=[('Mn 337 eV','25_55_Manganese',336.7,60,95,3,2),('Al 5.9 keV','13_27_Aluminum',5900,14.5,23,4,2),('Al 35 keV','13_27_Aluminum',34800,5.6,9.6,4,3),('Mn 2.4 keV','25_55_Manganese',2375,24,33,4,2)]
def one(y,nm,iso,E0,lo,hi,n,dg,t0=0,ex=None,trunc=2.5):
    t=np.sqrt(TE[1:]*TE[:-1]);i0=np.searchsorted(t,lo);m=(np.searchsorted(t,hi)-i0)//n;v=y[i0:i0+m*n].reshape(m,n).sum(1);T=np.sqrt(TE[i0:i0+m*n:n]*TE[i0+n:i0+m*n+1:n]);s=rf.tot(iso);x=np.log(T/np.sqrt(lo*hi))
    d,p,nn=rf.pd_(E0)
    def mod(q): 
        f=rf.fold(T,q[0],E0,lambda E:np.exp(-q[1]*s(E)),t0,hi=trunc) if ex is None else rf.fold(T,q[0]-ex,E0,lambda E:np.exp(-q[1]*s(E)),t0,lo=-.005,hi=.005)
        return f*np.exp(np.polyval(q[2:],x))
    b=[(least_squares(lambda q:(v-mod(q))/np.sqrt(v+1),[h,2e-3 if 'Al' not in nm else .05]+[0]*dg+[np.log(v.mean())],x_scale=[.05,1e-3 if 'Al' not in nm else .02]+[.1]*(dg+1))) for h in(18.4,18.7,19.0)]
    r=min(b,key=lambda r:r.cost);C=np.linalg.inv(r.jac.T@r.jac)**1.;return r.x,np.sqrt(np.diag(C)),2*r.cost,len(v)-len(r.x),T,v,mod(r.x),np.exp(np.polyval(r.x[2:],x))
if __name__=='__main__':
    fig,ax=plt.subplots(2,2,figsize=(12,8));y=H4[:,:,1:5,:,14:].sum((0,1,2,4))
    for a,(nm,iso,E0,lo,hi,n,dg) in zip(ax.flat,D):
        q,e,c2,nd,T,v,m,b=one(y,nm,iso,E0,lo,hi,n,dg);print(f'{nm:11s} H = {q[0]:.3f} +- {e[0]:.3f} m  n = {q[1]:.2e} at/b  chi2 {c2:.0f}/{nd}',flush=True)
        for l,k in(('t0 +0.1us',dict(t0=.1)),('t0 -0.1us',dict(t0=-.1)),('lambda<1.2 m',dict(trunc=1.2))):
            r=one(y,nm,iso,E0,lo,hi,n,dg,**k);print(f'      {l}: {r[0][0]:.3f}  chi2 {r[2]:.0f}',end='')
        yp=[one(H4[p][:,1:5,:,14:].sum((0,1,3)),nm,iso,E0,lo,hi,n,dg) for p in(0,1)];print('      low/high PI:',[f'{r[0][0]:.3f}+-{r[1][0]:.3f}' for r in yp])
        a.errorbar(T,v/b,np.sqrt(v)/b,fmt='.',color='k');a.plot(T,m/b,'C3');a.set(title=f'{nm}: height {q[0]:.2f} ± {e[0]:.2f} m',xlabel='time after the gamma flash (µs)',ylabel='counts / smooth curve')
    plt.tight_layout();plt.savefig('fig_silicon.png',dpi=130)
