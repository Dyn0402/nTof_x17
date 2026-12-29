"""shape2.py -- gain against time from the SHAPE of the plastic spectrum, second and final version (shape.py was unstable: free bins gave runaway solutions in toys).
Per bar: 12B spectrum B = exp(cubic spline in E), capture spectrum C = exp(cubic spline), C ends at ECAP with a smooth edge; counts of B and C free in every time slice; cosmics from beam-off with a free scale (prior 5 %).
The gain moves every component exactly (mV axis). g = 0 for slices >= ref. Neither a lifetime nor a rate enters."""
import numpy as np,pandas as pd,sys,os
from scipy.optimize import least_squares
from scipy.interpolate import CubicSpline
H='/media/ucla/work/ntof_pass2/holistic4/halflife/'; sys.path.insert(0,H+'r2'); os.chdir(H+'r2'); from et import TOFF,zo; os.chdir(H)
from load_util import mV_of,E_of
A=np.load(H+'w/ev.npy',mmap_mode='r'); RN=pd.read_csv(H+'w/runs.csv'); G0=pd.read_csv(H+'gainoff.csv').g.to_numpy(); NB=RN.n0.sum()+RN.n1.sum()
SL=np.array([14,16,20,25,32,42,55,79.]); ED=np.round(np.r_[np.arange(3.3,8.51,.2),9,9.5,10,10.5,11,12,13,14.5,20],2)
FE=np.linspace(2.9,21.,1200); KB=np.array([3.,4.2,5.5,7.,8.5,10.,11.5,13.,14.]); KC=np.array([3.,3.8,4.6,5.4,6.2,7.,7.7,8.4]); LX=(np.log(FE)[1:]+np.log(FE)[:-1])/2
def hist(ed,sl,i,a=None):
    a=A if a is None else a; k=a['i']==i; return np.histogram2d(a['E'][k],a['t'][k],[ed,sl])[0]
def cosm(ed,i,sg=1.):
    e=zo.E.to_numpy(float)[zo.i.to_numpy()==i]; a,b=i//2,i%2; return np.histogram(E_of(a,b,mV_of(a,b,e)*G0[i]*sg),ed)[0]/TOFF
def cum(S): return np.r_[0,np.cumsum((S[1:]+S[:-1])/2*np.diff(FE))]
_c={}
def basis(K): 
    if (k:=tuple(K)) not in _c: _c[k]=np.stack([CubicSpline(K,v,bc_type='natural')(np.clip(FE,K[0],K[-1]+.5)) for v in np.eye(len(K))],1)
    return _c[k]
class Fit:
    def __init__(s,N,cos,nb,ed,sl,i,ref=42.,mode='gain',ek=.05,cprior=.5,ecap=8.1,nC=None,hard=0.):
        s.__dict__.update(N=N,cos=cos,nb=nb,ed=ed,sl=sl,i=i,mode=mode,ek=ek,cp=cprior,hard=hard); s.ns=len(sl)-1; s.fr=[j for j in range(s.ns) if sl[j]<ref-1e-6]; s.a,s.b=i//2,i%2; s.mv=mV_of(s.a,s.b,ed); s.KC=KC if nC is None else np.linspace(3.,8.4,nC); s.cut=1/(1+np.exp((FE-ecap)/.12)); s.BB=basis(KB); s.BC=basis(s.KC); s.nB,s.nC=len(KB),len(s.KC)
        s.dt=np.diff(sl)*1e-3; s.e=29.3*(np.exp(-sl[:-1]/29.3)-np.exp(-sl[1:]/29.3)); s.pw=(sl[:-1]**-3.2-sl[1:]**-3.2); s.x=np.log(np.sqrt(sl[1:]*sl[:-1])/16.); s.hs=(FE-5)/2
        w=np.diff(ed); c=np.sqrt(ed[1:]*ed[:-1]); L=N[:,sl[:-1]>=ref-1e-6].sum(1)-cos*nb*s.dt[sl[:-1]>=ref-1e-6].sum(); ld=np.log(np.maximum(L/w/s.e[sl[:-1]>=ref-1e-6].sum(),1e-3)); ld=np.where(c>13.2,ld.max()-14,ld); b0=np.interp(KB,c,ld); E0=N[:,0]-cos*nb*s.dt[0]-np.exp(np.interp(c,c,ld))*w*s.e[0]; lc=np.log(np.maximum(E0/w/s.pw[0],1.)); q=c<7.9; c0=np.interp(s.KC,c[q],lc[q])
        # cosmic density as smooth curve for the gain derivative
        s.cd=np.exp(np.polyval(np.polyfit(np.log(c),np.log(np.maximum(cos/w,1e-7)),5),np.log(FE))); s.cd=np.where(FE<ed[0],np.interp(ed[0],FE,s.cd),s.cd); s.cc=cum(s.cd)
        s.p0=np.r_[b0,c0,np.zeros(s.ns-1),np.zeros(s.ns-1),0.,np.zeros(len(s.fr)),0.]
    def split(s,p): j=np.cumsum([s.nB,s.nC,s.ns-1,s.ns-1,1,len(s.fr),1]); return np.split(p,j[:-1])
    def mu(s,p,comp=False):
        b,c,la,lc,K,g,h=s.split(p); Bc=cum(np.exp(np.clip(s.BB@b,-30,40))); S=np.exp(np.clip(s.BC@c,-30,40))*s.cut; Cc=cum(S); Ch=cum(S*s.hs) if s.hard else None; a=s.e*np.exp(np.r_[la,0]); k=s.pw*np.exp(np.r_[0,lc]); m=np.zeros((len(s.ed)-1,s.ns)); M=[]
        for j in range(s.ns):
            x=g[s.fr.index(j)] if j in s.fr else 0.; ee=s.ed if x==0 else E_of(s.a,s.b,s.mv/(1+x*.01) if s.mode=='gain' else s.mv-x); F=lambda q:np.diff(np.interp(ee,FE,q)); f1=F(Bc)*a[j]; f2=(F(Cc)+(h[0]*s.x[j]*F(Ch) if s.hard else 0))*k[j]; f3=(s.cos+F(s.cc)-np.diff(np.interp(s.ed,FE,s.cc)))*s.nb*s.dt[j]*(1+K[0]*s.ek); m[:,j]=f1+f2+f3; M.append((f1,f2,f3))
        return (m,M) if comp else m
    def res(s,p):
        m=np.maximum(s.mu(p),.05); n=s.N; d=2*(m-n+np.where(n>0,n*np.log(np.maximum(n,1e-9)/m),0)); b,c,la,lc,K,g,h=s.split(p); return np.r_[(np.sign(n-m)*np.sqrt(np.maximum(d,0))).ravel(),lc/s.cp,K,(b-s.p0[:s.nB])[-1]/3,(c-s.p0[s.nB:s.nB+s.nC])/5,h/(s.hard or 1e-3)]
    def run(s,p0=None):
        o=least_squares(s.res,s.p0 if p0 is None else p0,x_scale='jac',method='trf',xtol=1e-10,ftol=1e-10,max_nfev=80); V=np.linalg.pinv(o.jac.T@o.jac); j=s.nB+s.nC+2*(s.ns-1)+1; k=len(s.fr); s.p=o.x; s.V=V; s.g=o.x[j:j+k]; s.Vg=V[j:j+k,j:j+k]; s.chi=(s.res(o.x)[:s.N.size]**2).sum(); s.ndf=s.N.size-(s.nB+s.nC+2*(s.ns-1)+k); s.K=1+o.x[j-1]*s.ek; s.eK=V[j-1,j-1]**.5*s.ek; return s
def comb(R):
    W=sum(np.linalg.inv(v) for _,v in R); V=np.linalg.inv(W); m=V@sum(np.linalg.inv(v)@g for g,v in R); return m,V,sum((g-m)@np.linalg.inv(v)@(g-m) for g,v in R),(len(R)-1)*len(m)
class Fit2(Fit):
    """Fit with a factor per energy bin, common to all time slices (takes the fine structure of the spectrum that the splines miss)"""
    fac=1.
    def res(s,p):
        N=s.N; 
        m=np.maximum(s.mu(p)*s.fac,.05); d=2*(m-N+np.where(N>0,N*np.log(np.maximum(N,1e-9)/m),0)); b,c,la,lc,K,g,h=s.split(p); return np.r_[(np.sign(N-m)*np.sqrt(np.maximum(d,0))).ravel(),lc/s.cp,K,(b-s.p0[:s.nB])[-1]/3,(c-s.p0[s.nB:s.nB+s.nC])/5,h/(s.hard or 1e-3)]
    def run(s):
        super().run()
        for _ in range(2):
            s.fac=(s.N.sum(1)/np.maximum(s.mu(s.p).sum(1),.05))[:,None]; Fit.run(s,s.p)
        s.ndf-=len(s.N)-s.nB; return s
