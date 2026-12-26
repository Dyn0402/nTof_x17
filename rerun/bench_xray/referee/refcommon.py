import os,numpy as np,pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm
W=os.path.join(os.environ.get('WORK_DATA','/media/ucla/work'),'nTof_x17/bench_xray/'); O=W+'referee/'
def pool():
    d=pd.read_parquet(W+'fit/points2_low_pool.parquet'); d['S']=d.row.map(lambda r:r if r in('A1','A2') else('lowA' if r[0]=='A' else 'lowB')); d['mu']=d.r_mu>12; return d
SM=['A1','A2','lowA','lowB']
LO,HI,BW=.15,2.15,.05; ed=np.arange(LO,HI+1e-9,BW); fine=np.arange(LO,HI,.01)+.005; nb=len(ed)-1; J=5
def G(m,mu,s): return np.exp(-.5*((m-mu)/s)**2)/s/2.5066
# smooth null shapes, unnormalised, on the fine grid
L=np.log(fine)
def expo_thr(p): return np.exp(-fine/abs(p[0]+1e-3))/(1+np.exp(-np.clip((fine-p[1])/max(abs(p[2]),.01),-50,50)))+abs(p[3])*.05
def logn(p): return np.exp(-.5*((L-p[0])/max(abs(p[1]),.1))**2)/fine+abs(p[2])*.05
def cub(p): x=fine-.8; return np.exp(np.clip(p[0]*x+p[1]*x*x+p[2]*x**3,-50,50))
NULL={'exp x threshold':(expo_thr,[.6,.2,.05,.1]),'log-normal + flat':(logn,[-.6,.6,.2]),'exp(cubic)':(cub,[-1.5,.3,.1])}
def nor(y): s=y.reshape(nb,J).sum(1); return s/s.sum()
def nll(y,h): y=np.maximum(y,1e-9); return 2*(y.sum()-h.sum()+np.where(h>0,h*np.log(np.maximum(h,1e-9)/y),0).sum())
def f0(h,k,p0=None):
    fn,s=NULL[k]; f=lambda p:nll(h.sum()*nor(fn(p)),h)
    c=[minimize(f,q,method='Nelder-Mead',options=dict(maxiter=600,xatol=1e-3,fatol=1e-3)) for q in ([s] if p0 is None else [p0])+([] if p0 is not None else [np.array(s)*1.4])]
    return min(c,key=lambda r:r.fun)
def f1(h,k,p0,win,sig,starts=None):
    """null + one Gaussian, mean in win, width in sig, yield >= 0"""
    fn,_=NULL[k]; n=h.sum()
    def md(p): a=1/(1+np.exp(-np.clip(p[0],-30,30))); return n*((1-a)*nor(fn(p[3:]))+a*nor(G(fine,p[1],p[2])+1e-12))
    def f(p): return 1e6 if not(win[0]<=p[1]<=win[1] and sig[0]<=p[2]<=sig[1]) else nll(md(p),h)
    B=None
    for m in (starts or np.linspace(win[0]+.02,win[1]-.02,3)):
        r=minimize(f,[-1.,m,np.mean(sig),*p0],method='Nelder-Mead',options=dict(maxiter=900,xatol=1e-3,fatol=1e-3,adaptive=True))
        if B is None or r.fun<B.fun: B=r
    a=1/(1+np.exp(-B.x[0])); return B,a*n,md(B.x)
def H(m): return np.histogram(m,ed)[0]
