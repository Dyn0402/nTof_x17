"""base.py -- own data access and binned Poisson fit of the time distribution (scipy minimize on the exact likelihood, numerical Hessian)."""
import numpy as np,pandas as pd
from scipy.optimize import minimize
O='/media/dylan/data/x17/holistic2/ref_life/'; z=np.load(O+'ref.npz'); H=z['H']; RUN=z['run']; EB=z['EB']; TB=z['TB']
W=pd.read_parquet(O+'windows.parquet').reset_index(drop=True); Zv=pd.read_parquet(O+'zero.parquet'); BAD={224622,224627,224651,224658,224706}
off=W[(~W.beam)&(W.run>=224608)&~W.run.isin(BAD)]; zo=Zv[(~Zv.beam)&Zv.run.isin(off.run.unique())&(Zv.t<80)]; zo=zo.reset_index(drop=True); nn=zo.groupby(['run','b']).E.transform('size'); nbad=zo[nn>12].groupby(['run','b']).ngroups; zo=zo[nn<=12]
TOFF=(len(off)-nbad)*.08; bw=W[(W.q>.1)&W.beam&W.run.isin(RUN)]
cl=(bw.q>.86).astype(int); NB=np.array([[((bw.run==r)&(cl==c)).sum() for c in(0,1)] for r in RUN]); QQ=np.array([[bw.q[(bw.run==r)&(cl==c)].sum() for c in(0,1)] for r in RUN]); I8=np.array([bw.i8[(bw.run==r)].mean() for r in RUN])
OFF=np.histogram2d(zo.i,zo.E,[np.arange(9)-.5,EB])[0]
def es(a,b): return (EB[:-1]>=a-1e-6)&(EB[1:]<=b+1e-6)
def ts(a,b): return (TB[:-1]>=a-1e-6)&(TB[1:]<=b+1e-6)
def expo(T,tau): return tau*(np.exp(-T[:-1]/tau)-np.exp(-T[1:]/tau))
def powr(T,n,t0=25.): return t0*((T[:-1]/t0)**(1-n)-(T[1:]/t0)**(1-n))/(n-1)
def maxw(T,n,Tk=300.,t0=25.,L=19.5):
    x=T[:-1]+np.diff(T)*np.array([.1,.3,.5,.7,.9])[:,None]; return ((x/t0)**-n*np.exp(-5.227e-9*(L/(x*1e-3))**2/(8.617e-5*Tk))).mean(0)*np.diff(T)
def fit(n,comps,T,const,pri=None,tail='power',free_n=True,n_pri=(4,.5),free_c=False,ec=0.,tau0=29.,extra=None,nfix=4.):
    """mu = A expo(tau) + B tail(n) + const*(1) + dc*dt ; dc has a Gaussian prior ec (Hz-equivalent, same unit as const per ms) or is free"""
    dt=np.diff(T); ex=0 if extra is None else extra; f=powr if tail=='power' else maxw
    def mu(p): return p[0]*sA*expo(T,p[1])+p[2]*sA*.01*f(T,p[4] if free_n else nfix)+(const+p[3]*sC)*dt+ex
    sA=max((n-const*dt).sum()/expo(T,29.).sum(),1); sC=max(const*.1,1)
    def nll(p):
        m=mu(p)
        if (m<=0).any() or p[1]<10 or p[1]>60: return 1e12
        v=(m-n*np.log(m)).sum()
        if not free_c and ec>0: v+=(p[3]*sC/ec)**2/2
        if not free_c and ec==0: v+=(p[3]*1e4)**2/2
        if free_n: v+=((p[4]-n_pri[0])/n_pri[1])**2/2
        else: v+=(p[4]-4)**2/2
        return v
    # Gauss-Newton with priors
    p=np.array([.97,tau0,.5,0.,4.]); st=np.array([1e-4,1e-3,1e-3,1e-3,1e-3])
    def step(p):
        m=np.maximum(mu(p),1e-9); J=np.stack([(mu(p+e)-mu(p-e)) for e in np.diag(st)],1)/(2*st); F=(J/m[:,None]).T@J; g=J.T@((n-m)/m)
        if not free_c: k=(sC/ec)**2 if ec>0 else 1e8; F[3,3]+=k; g[3]-=k*p[3]
        k=1/n_pri[1]**2 if free_n else 1.; F[4,4]+=k; g[4]-=k*(p[4]-4 if not free_n else p[4]-n_pri[0]); return F,g
    L=nll(p)
    for _ in range(200):
        F,g=step(p); d=np.linalg.solve(F,g); s=1.
        while s>1e-6 and nll(p+s*d)>L+1e-9: s/=2
        if s<=1e-6: break
        L2=nll(p+s*d); p=p+s*d
        if abs(L-L2)<1e-9: break
        L=L2
    F,_=step(p); C=np.linalg.inv(F); m=mu(p); chi=2*(m-n+np.where(n>0,n*np.log(np.maximum(n,1)/m),0)).sum()
    return dict(tau=p[1],err=C[1,1]**.5,n=p[4],c=const+p[3]*sC,ec=C[3,3]**.5*sC,B=p[2]*sA*.01,A=p[0]*sA,chi2=chi,ndf=len(n)-3-(free_n)-(free_c),mu=m,p=p)
def data(E=(3.3,7.5),t=(20,79),runs=None,bars=range(8),cls=(0,1),a8=0.,cosscale=None):
    r=np.ones(len(RUN),bool) if runs is None else runs; e=es(*E); k=ts(*t); T=np.r_[TB[:-1][k],TB[1:][k][-1]]; h=H[r][:,list(bars)][:,:,e][:,:,:,k][:,:,:,:,list(cls)].sum((0,1,2,4)).astype(float)
    nb=NB[r][:,list(cls)].sum(); q=QQ[r][:,list(cls)].sum(); o=OFF[list(bars)][:,e].sum(1); cs=np.ones(len(o)) if cosscale is None else np.asarray(cosscale)[list(bars)]
    acc=h[:,1]; acc=np.full(len(acc),0.)+np.poly1d(np.polyfit((T[1:]+T[:-1])/2,acc,2))((T[1:]+T[:-1])/2) if acc.sum()>50 else acc*0+acc.mean()
    i8=(I8[r]*NB[r].sum(1)).sum()/NB[r].sum()*nb+q*np.exp(-.045/1.21)
    return dict(n=h[:,0],acc=np.maximum(acc,0),T=T,nb=nb,q=q,cos=(o*cs).sum()/TOFF*nb*1e-3,x8=i8*1e-3)   # cos: counts per ms ; x8: counts per ms per Hz of A8
