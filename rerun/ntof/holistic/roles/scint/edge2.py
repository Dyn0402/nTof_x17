"""Effective trigger edges from the turn-on on cand2 (role trigger's 160-bunch pulse cache), DREAM really live: > 215 us after the previous trigger and > 1200 us after the 4th last.
Model: eps = P Phi((x-m)/s) + 0.002. Plastic bar: wall sum >= 1.5 edge, other bar < 0.7 edge. Wall group: plastic >= 1.3 edge, other groups < 0.6 edge.
-> edges.csv (all), edges_run.csv, edges_time.csv, edges_ppp.csv, turnon.csv"""
import warnings; warnings.filterwarnings('ignore')
import pandas as pd,numpy as np,glob,sys
from scipy.optimize import minimize; from scipy.stats import norm
WT=np.array([26,35,38,40.]);PT=np.array([118,140,157,135.]); SC=[f's{i}' for i in range(4)]
def load():
    C=[]
    for f in sorted(glob.glob('cand2/*.parquet')):
        c=pd.read_parquet(f); w=c[SC].max(axis=1).to_numpy(); p=np.maximum(c.p1,c.p2).to_numpy(); a=c.arm.to_numpy()
        k=(c.since>215)&(c.since4>1200)&(c.t>1.2)&(c.t<74)&(c.t<c.tlast+3)&(w>.5*WT[a])&(p>.5*PT[a]); c=c[k]; C.append(c.assign(f=c.dt.abs()<60))
    return pd.concat(C,ignore_index=True)
def sel(C,a,kind,ch):
    c=C[C.arm==a]; S=c[SC].to_numpy()
    if kind=='plastic': return c[(S.max(1)>=1.5*WT[a])&(c[f'p{3-ch}']<.7*PT[a])].assign(x=lambda d:d[f'p{ch}']),PT[a]
    o=np.delete(S,ch-1,1).max(1); return c[(np.maximum(c.p1,c.p2)>=1.3*PT[a])&(o<.6*WT[a])].assign(x=lambda d:d[f's{ch-1}']),WT[a]
def fit(d,x0,lo=.6,hi=2.,boot=0,nmin=25):
    d=d[(d.x>lo*x0)&(d.x<hi*x0)]; x=d.x.to_numpy()/x0; f=d.f.to_numpy(); near=int((np.abs(x-1.03)<.12).sum())
    if near<nmin or f.sum()<20: return dict(m=np.nan,em=np.nan,s=np.nan,P=np.nan,n=len(x),near=near)
    def nll(p,x=x,f=f):
        P=1/(1+np.exp(-p[2])); e=np.clip(P*norm.cdf((x-p[0])/np.exp(p[1]))+.002,1e-6,1-1e-6); return -(np.log(e[f]).sum()+np.log(1-e[~f]).sum())+.5*((p[1]+3.8)/.8)**2
    g=np.arange(.85,1.35,.01); s0=[nll([q,-3.8,2.5]) for q in g]; r=minimize(nll,[g[int(np.argmin(s0))],-3.8,2.5],method='Nelder-Mead',options=dict(xatol=1e-4,fatol=1e-3,maxiter=600)); p=r.x
    q=np.arange(-.06,.0601,.002); L=np.array([minimize(lambda z:nll([p[0]+u,*z]),p[1:],method='Nelder-Mead',options=dict(xatol=1e-2,fatol=1e-2,maxiter=80)).fun for u in q])-r.fun; ok=q[L<.5]; em=max((ok.max()-ok.min())/2,.001) if len(ok) else .001
    return dict(m=p[0]*x0,em=em*x0,s=np.exp(p[1])*x0,P=1/(1+np.exp(-p[2])),n=len(x),near=near)
CH=[(a,'plastic',b) for a in range(4) for b in(1,2)]+[(a,'wall',g) for a in range(4) for g in(1,2,3,4)]
def table(C,by=None,name=None):
    R=[]
    for a,k,c in CH:
        d,x0=sel(C,a,k,c)
        for v,q in ([('all',d)] if by is None else d.groupby(by(d),observed=True)): R.append(dict(arm='ABCD'[a],kind=k,ch=c,slice=str(v),**fit(q,x0)))
    R=pd.DataFrame(R); R.to_csv(name,index=False); return R
if __name__=='__main__':
    C=load(); print(len(C),sorted(C.run.unique())); C.to_parquet('live_cand.parquet')
    R=table(C,None,'edges.csv'); print(R.round(3).to_string())
