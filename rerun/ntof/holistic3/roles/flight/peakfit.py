"""peakfit.py TAG runs -- height of the target from capture peaks of Al (5.9 keV) and Mn (337 eV) in the wall + plastic singles.
Model: smooth x [1 + A * fold(beam transmission x capture yield)], beam transmission from the silicon-monitor fit."""
import numpy as np,rf,sys
from scipy.optimize import least_squares
nAl,nMn=2.33e-2,9.9e-5; tAl,tMn=rf.tot('13_27_Aluminum'),rf.tot('25_55_Manganese')
def cap(n): e,s=rf.xs('Capture',n); return lambda E:np.interp(E,e,s)
P=[('Al 5.9 keV','13_27_Aluminum',5900,14.8,23,3,2),('Mn 337 eV','25_55_Manganese',337,62,100,5,2),('Al 35 keV','13_27_Aluminum',34800,5.8,9.6,3,2)]
def load(runs,a0=3,a1=13,f=('WAL','PSS')):
    Y=0
    for r in runs:
        z=np.load(f'd/f_{r}.npz');TE=z['TE']/1e3
        for k in z.files:
            if k[:2]=='H_' and k[2:5] in f: Y=Y+z[k].sum(0)[:,a0:a1].sum(1)
    return Y,TE
def fit(Y,TE,p,ns=0.,t0=0.,starts=(19.0,19.3,19.6,19.9),null=False,tr=2.5):
    nm,iso,E0,lo,hi,n,dg=p;t=np.sqrt(TE[1:]*TE[:-1]);i0=np.searchsorted(t,lo);m=(np.searchsorted(t,hi)-i0)//n;v=Y[i0:i0+m*n].reshape(m,n).sum(1);T=np.sqrt(TE[i0:i0+m*n:n]*TE[i0+n:i0+m*n+1:n]);x=np.log(T/np.sqrt(lo*hi));c=cap(iso);tt=rf.tot(iso);s0=c(np.linspace(E0*.95,E0*1.05,400)).max()
    trn=lambda E:np.exp(-nAl*tAl(E)-nMn*tMn(E)); sm=lambda E:c(E)/s0*(-np.expm1(-ns*tt(E))/(ns*tt(E)) if ns>0 else 1)*trn(E)
    def mod(q): return np.exp(np.polyval(q[2:],x))*(1+q[1]*rf.fold(T,q[0],E0,sm,t0,hi=tr))
    if null: r=least_squares(lambda q:(v-np.exp(np.polyval(q,x)))/np.sqrt(v+1),[0]*dg+[np.log(v.mean())]);return 2*r.cost
    b=[least_squares(lambda q:(v-mod(q))/np.sqrt(v+1),[h,.1]+[0]*dg+[np.log(v.mean())],x_scale=[.05,.05]+[.1]*(dg+1)) for h in starts];r=min(b,key=lambda r:r.cost);C=np.linalg.pinv(r.jac.T@r.jac);return r.x,np.sqrt(np.diag(C)),2*r.cost,len(v)-len(r.x),T,v,mod(r.x),np.exp(np.polyval(r.x[2:],x))
if __name__=='__main__':
    for f in (('WAL','PSS'),('WAL',),('PSS',)):
        Y,TE=load(sys.argv[2:],f=f);print(sys.argv[1],f)
        for p in P:
            q,e,c2,nd,*_=fit(Y,TE,p);print(f'  {p[0]:11s} H = {q[0]:.3f} +- {e[0]:.3f} m  A {q[1]:.3f} +- {e[1]:.3f}  chi2 {c2:.0f}/{nd}, without peak {fit(Y,TE,p,null=True):.0f}',flush=True)
