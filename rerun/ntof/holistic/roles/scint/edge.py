"""Effective trigger edges from the turn-on: P(DREAM trigger within 100 ns | candidate, DREAM live) = plateau(t) x Phi((x - m)/s). MLE; one plateau per time slice.
Plastic bar b: wall group sum >= 1.5 x nominal edge, other bar < 0.7 x its edge. Wall group g: plastic >= 1.3 x edge, other groups < 0.6 x edge. -> edges.csv edges_runs.csv edges_time.csv edges_ppp.csv"""
import warnings; warnings.filterwarnings('ignore')
import pandas as pd,numpy as np,glob
from scipy.optimize import minimize; from scipy.stats import norm
WT=np.array([26,35,38,37.]);PT=np.array([118,142,155,137.]); TB=np.array([1.2,5,12,20,30,74])
def load():
    C=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob('cand/*.parquet'))],ignore_index=True)
    return C[(C.since>400)&(C.t>1.2)&(C.t<74)&(C.t>C.tfirst+.3)].assign(f=lambda d:d.dt.abs()<100)
def sel_p(C,a,b):
    S=C[[f's{i}' for i in range(4)]].max(axis=1); return C[(C.arm==a)&(S>=1.5*WT[a])&(C[f'p{3-b}']<.7*PT[a])].assign(x=lambda d:d[f'p{b}'])
def sel_w(C,a,g):
    o=C[[f's{i}' for i in range(4) if i!=g]].max(axis=1); return C[(C.arm==a)&(C[['p1','p2']].max(axis=1)>=1.3*PT[a])&(o<.6*WT[a])].assign(x=lambda d:d[f's{g}'])
def fit(d,x0,lo=.55,hi=2.2):
    d=d[(d.x>lo*x0)&(d.x<hi*x0)]; x=d.x.to_numpy(); f=d.f.to_numpy(); tb=np.clip(np.digitize(d.t,TB)-1,0,len(TB)-2); u,ti=np.unique(tb,return_inverse=True)
    if f.sum()<15 or (~f).sum()<15: return None
    def nll(p):
        m,s=p[0]*x0,np.exp(p[1])*x0; pl=1/(1+np.exp(-p[2:])); e=np.clip(pl[ti]*norm.cdf((x-m)/s)+1e-3,1e-6,1-1e-6); return -(np.log(e[f]).sum()+np.log(1-e[~f]).sum())+.5*((p[1]+3.5)/1.)**2+.5*(((p[2:]-1)/3)**2).sum()
    best=None
    for m0 in (.95,1.,1.05,1.12,1.2):
        r=minimize(nll,np.r_[m0,-3.5,np.ones(len(u))],method='Nelder-Mead',options=dict(maxiter=4000,xatol=1e-4,fatol=1e-3))
        if best is None or r.fun<best.fun: best=r
    # profile error on m
    p=best.x; g=np.arange(-.12,.1201,.004); L=[]
    for q in g:
        r=minimize(lambda z:nll(np.r_[p[0]+q,z]),p[1:],method='Nelder-Mead',options=dict(maxiter=300,xatol=1e-3,fatol=1e-2)); L.append(r.fun-best.fun)
    L=np.array(L); ok=g[L<.5]; e=max((ok.max()-ok.min()+.004)/2 if len(ok) else .002,.002)
    return dict(m=p[0]*x0,em=e*x0,s=np.exp(p[1])*x0,n=len(d),near=int((abs(x/x0-p[0])<.1).sum()),plat=np.round(1/(1+np.exp(-p[2:])),2).tolist())
if __name__=='__main__':
    C=load(); print(len(C),sorted(C.run.unique())); R=[]
    for a in range(4):
        for b in (1,2): r=fit(sel_p(C,a,b),PT[a]); R.append(dict(arm='ABCD'[a],kind='plastic',ch=b,**(r or {}))); print(R[-1],flush=True)
        for g in range(4): r=fit(sel_w(C,a,g),WT[a],.5,2.6); R.append(dict(arm='ABCD'[a],kind='wall',ch=g+1,**(r or {}))); print(R[-1],flush=True)
    pd.DataFrame(R).to_csv('edges.csv',index=False)
