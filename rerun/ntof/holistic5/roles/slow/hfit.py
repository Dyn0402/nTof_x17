"""hfit.py -- own hydrogen fit, 1-4 MeV in .25 MeV steps: data = h x H(2.2 MeV captures) + n x other captures + edge, scale nuisance 1 %, per target, time bin and arm. Forms: free tail (extra x smooth hard shape) or not. -> hfit.csv"""
import numpy as np,pandas as pd
from scipy.optimize import least_squares
Z=np.load('/media/ucla/work/ntof_pass2/holistic4/moder/cube.npz'); T=Z['T']; EE=Z['E'] if 'E' in Z.files else None; print(Z.files,T,None if EE is None else EE[:16], Z['D_none_0'].shape)
BARS=['A1','A2','B1','B2','C1','C2','D1','D2']; NB=12; ed=Z['EB']
def shift(y,g):        # energies x (1+g): rebin by the cumulative sum
    c=np.r_[0,np.cumsum(y)]; return np.diff(np.interp(ed/(1+g),ed,c))
def fit(p,I,J,tail,gfix=None):
    s=lambda k:Z[k][I][:,J].sum((0,1)); d,v=s(f'D_{p}_0'),s(f'V_{p}_0'); f=lambda k:(Z[k][0][I][:,J].sum((0,1)),Z[k][1][I][:,J].sum((0,1))); H,vH=f(f'H_{p}'); N,vN=f(f'N_{p}'); E,vE=f('E_3He' if p=='3He' else 'E_none'); w=slice(0,NB)

    def res(x):
        h,n,g=x[:3]; t=x[3] if tail else 0; m=shift(h*H+n*N+E,g)+t*np.exp(-(ed[:-1]-1)/6)*N[:NB].mean(); V=v+h*h*vH+n*n*vN+vE+(.01*d)**2; return np.r_[((d-m)/np.sqrt(V))[w],g/.01]
    x0=[1,1.3,0]+([.3] if tail else []); r=least_squares(res,x0); C=np.linalg.pinv(r.jac.T@r.jac); return r.x,np.sqrt(np.diag(C)),2*r.cost,NB+1-len(x0),H[3:6].sum(),d[3:6].sum()
R=[]
TB=[(i,) for i in range(len(T)-1)]+[(0,1,2),(3,4,5,6),(7,8)]
for p in('none','B4C','3He'):
    for arm in('ABCD','A','B','C','D'):
        I=[i for i,b in enumerate(BARS) if b[0] in arm]
        for J in(TB if arm=='ABCD' else TB[-3:]):
            for tail in(0,1):
                x,e,c,nd,H,d=fit(p,I,list(J),tail); R.append(dict(per=p,arm=arm,t0=T[J[0]],t1=T[J[-1]+1],tail=tail,h=x[0],eh=e[0],n=x[1],en=e[1],g=x[2],chi2=c,ndf=nd,Hstep=H,dstep=d))
R=pd.DataFrame(R); R.to_csv('hfit.csv',index=False); pd.set_option('display.width',200); print(R.round(3).to_string())
