"""silver.py -- the 5.19 eV silver peak with no target: distribution of (height + extra path) by non-negative least squares; test of Sb"""
import numpy as np,rf
from brfit import load
from scipy.optimize import nnls
iso=lambda l:(lambda E:sum(a*np.interp(E,*rf.xs('Capture',n)) for n,a in l)); AG=iso([('47_107_Silver',.518),('47_109_Silver',.482)]); SB=iso([('51_121_Antimony',.572),('51_123_Antimony',.428)])
R=['224345','224347','224353']; Y,TE=load(R,'PSS',4,13);Y2,_=load(R,'WAL',4,13);Y=Y+Y2;t=np.sqrt(TE[1:]*TE[:-1]);n=8;q=(t>270)&(t<900);v=Y[q];m=len(v)//n;v=v[:m*n].reshape(m,n).sum(1);T=np.exp(np.log(t[q][:m*n]).reshape(m,n).mean(1));x=np.log(T/500);d,p,_=rf.pd_(5.2,db=.05)
hs=np.arange(16.4,22.01,.4)
def basis(f,E0,h): return (p[:,None]*f(rf.Ev((h+d)[:,None]/(T+h/rf.c)[None]))).sum(0)/f(np.linspace(E0*.97,E0*1.03,600)).max()
def run(f,E0,lab):
    S=v.mean();sm=[s*x**k*v/v for k in range(4) for s in(1,-1)];B=[basis(f,E0,h)*np.interp(T,T,v/S) for h in hs];A=np.array(sm+B).T;w=np.sqrt(v)/S;c,r=nnls(A/w[:,None],v/S/w);a=c[8:]
    cu=np.cumsum(a)/a.sum() if a.sum()>0 else a;print(lab,'chi2',round(r**2),len(v)-4-(a>0).sum(),'mean height',round((a*hs).sum()/a.sum(),2),'rms',round(((a*hs**2).sum()/a.sum()-((a*hs).sum()/a.sum())**2)**.5,2),dict(zip(hs.round(1).tolist(),a.round(3).tolist())))
run(AG,5.19,'Ag');run(SB,6.24,'Sb');c=np.linalg.lstsq(np.array([x**k for k in range(4)]).T/(np.sqrt(v)/v.mean())[:,None],v/v.mean()/(np.sqrt(v)/v.mean()),rcond=None);print('none chi2',c[1])
