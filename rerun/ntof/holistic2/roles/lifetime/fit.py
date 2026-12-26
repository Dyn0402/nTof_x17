"""fit.py -- binned Poisson likelihood for the 12B lifetime. All printed lifetimes are blinded (blind.bl)."""
import numpy as np,pandas as pd,warnings; from scipy.optimize import minimize,least_squares
from blind import bl
import os
warnings.filterwarnings('ignore')
class Data:
    def __init__(s,runs=None):
        z=np.load('cube.npz'); s.H=z['H'].astype('f8'); s.O=z['O']; s.OR=z['OR']; s.EE=z['EE']; s.TE=z['TE']; s.R=pd.read_csv('runs.csv'); s.Toff=s.OR[:,1].sum()*.08; s.parity=s.R.run%2
D=None
def data():
    global D
    if D is None: D=Data()
    return D
def get(E,runs=None,bars=slice(None),cls=(0,1),t0=12.,t1=79.,off=1.):
    d=data(); r=np.ones(len(d.R),bool) if runs is None else np.asarray(runs); e=(d.EE[:-1]>=E[0]-1e-6)&(d.EE[1:]<=E[1]+1e-6); k=(d.TE[:-1]>=t0-1e-6)&(d.TE[1:]<=t1+1e-6); T=np.r_[d.TE[:-1][k],d.TE[1:][k][-1]]
    h=d.H[r][:,bars][:,:,e][:,:,:,k][...,list(cls)].sum((0,1,2,5)); nb=sum(d.R[f'nb{c}'][r].sum() for c in cls); Q=sum(d.R[f'q{c}'][r].sum() for c in cls); no=d.O[:,bars][:,:,e].sum()
    return dict(n=h[:,0],acc=h[:,1],T=T,nb=nb,Q=Q,cos=no/d.Toff*nb*np.diff(T)*1e-3,ecos=1/max(no,1)**.5,nev=h[:,0].sum())
def P(T,tau): return np.exp(-T[:-1]/tau)-np.exp(-T[1:]/tau)
MAXW=False
def tail(T,n,t_=25.):
    if MAXW:
        x=np.stack([T[:-1]+(T[1:]-T[:-1])*(i+.5)/8 for i in range(8)]); return ((x/t_)**-n*np.exp(-5.227e-9*(19.5/(x*1e-3))**2/.0253)).mean(0)*np.diff(T)
    return (T[:-1]**(1-n)-T[1:]**(1-n))/(n-1)*t_**n
def fitH(g,shape=None,slow=0.,eslow=.0,x13=.0,gain=None,n0=None,fixcos=True):
    """exponential + cosmics (penalty) + accidentals + leak*shape (shape: capture time profile in the same bins, >=0)"""
    T=g['T']; acc=np.full(len(T)-1,0.)+smooth(g['acc']); c=g['cos']; dt=np.diff(T)*1e-3*g['nb']; n=g['n']; rc=max(c.sum()/dt.sum(),1e-9); ec=np.hypot(g['ecos']*rc,eslow)/(rc+slow); gg=1. if gain is None else gain; N0=max((n-c-acc).sum(),10)
    def mu(p): t=p[1]*29; m=P(T,t)+x13*P(T,24.76)*(np.exp(-0.)) ; m=m*gg/(np.exp(-T[0]/29)-np.exp(-T[-1]/29))*N0*p[0]; return np.maximum(m+(c+slow*dt)*(1+ec*p[2])+acc+(p[3]*shape/shape.sum()*N0 if shape is not None else 0),1e-6)
    return solve(mu,n,[1,1,0]+([.02] if shape is not None else [0.]),2,[0,1,2]+([3] if shape is not None else []))
def smooth(a):
    if a.sum()<1: return a*0
    k=np.ones(5)/5; return np.convolve(np.pad(a,2,mode='edge'),k,'valid')
def solve(mu,n,p0,pen,fr):
    p0=np.array(p0,float)
    def full(x): p=p0.copy(); p[fr]=x; return p
    def res(x): p=full(x); m=mu(p); d=2*(m-n+np.where(n>0,n*np.log(np.maximum(n,1e-9)/m),0)); return np.r_[np.sign(m-n)*np.sqrt(np.maximum(d,0)),p[pen] if pen is not None else 0]
    x=p0[fr]; lo=np.array([{0:0.,1:.5,2:-20.,3:-5.,4:.2}[i] for i in fr]); hi=np.array([{0:5.,1:2.,2:20.,3:1e3,4:2.4}[i] for i in fr])
    J=lambda x:np.stack([(res(x+h)-res(x-h))/2e-4 for h in np.eye(len(x))*1e-4],1); o=min((least_squares(res,x,jac=J,bounds=(lo,hi),xtol=1e-12,ftol=1e-12) for x in ([x] if 4 not in fr else [x,np.where(np.array(fr)==4,.7,x),np.where(np.array(fr)==4,1.4,x)])),key=lambda o:o.cost); p=full(o.x); m=mu(p)
    G=np.stack([(mu(full(o.x+h))-mu(full(o.x-h)))/2e-4 for h in np.eye(len(fr))*1e-4],1); F=(G/m[:,None]).T@G
    if pen in fr: j=fr.index(pen); F[j,j]+=1
    C=np.linalg.pinv(F); i=fr.index(1); return dict(tau=p[1]*29,err=C[i,i]**.5*29,p=p,fr=fr,C=C,chi2=(res(o.x)**2).sum(),ndf=len(n)-len(fr)+(pen in fr),mu=m)
def fitL(g,mode='power',n=None,slow=0.,eslow=0.,x13=0.,shape=None,free_const=False,two=False):
    """12B + constant + accidentals + tail (power law t^-n, n free when None; or a given shape)"""
    T=g['T']; acc=smooth(g['acc']); c=g['cos']; dt=np.diff(T)*1e-3*g['nb']; rc=max(c.sum()/dt.sum(),1e-9); ec=np.hypot(g['ecos']*rc,eslow)/(rc+slow); nn=g['n']; N0=(nn-c-acc).sum(); W=np.exp(-T[0]/29)-np.exp(-T[-1]/29); tz=T[0]
    if free_const: ec=1.
    def mu(p): m=(P(T,p[1]*29)+x13*P(T,24.76))/W*N0*p[0]+(c+slow*dt)*(1+ec*p[2])+acc; tl=shape/shape.sum()*N0*p[3] if shape is not None else tail(T,p[4]*5,tz)*p[3]*N0/500; return np.maximum(m+tl,1e-6)
    p0=[.97,1,0,1. if shape is None else .05,1. if n is None else n/5]; return solve(mu,nn,p0,2,[0,1,2,3]+([4] if (n is None and shape is None) else []))
def shape_scale(n,s): return .05*n[0]/s[0]
def show(lab,o): print(f"{lab:44s} tau(blind) {bl(o['tau']):7.3f} +- {o['err']:.3f}  chi2 {o['chi2']:.0f}/{o['ndf']}  p {np.round(o['p'][[0,2,3]+([4] if len(o['p'])>4 else [])],3)}",flush=True)
