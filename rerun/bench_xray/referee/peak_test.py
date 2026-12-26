"""peak_test.py -- C1: null (three smooth shapes) against null + Gaussian, mean free 0.35-0.60, width free 0.025-0.08, toys from the fitted null. per sample; muon and no-muon points"""
from refcommon import *; from concurrent.futures import ProcessPoolExecutor
WIN,SIG=(.35,.60),(.025,.08); NT=300
def one(a):
    s,mu,k,h,seed=a; rng=np.random.default_rng(seed); r=f0(h,k); y=h.sum()*nor(NULL[k][0](r.x)); b,n,_=f1(h,k,r.x,WIN,SIG); t=max(r.fun-b.fun,0)
    T=[]; F=[]
    for _ in range(NT):
        q=rng.poisson(y); r0=f0(q,k,r.x); T.append(max(r0.fun-f1(q,k,r0.x,WIN,SIG,[.42,.52])[0].fun,0)); F.append(r0.fun)
    T=np.array(T); p=(np.sum(T>=t)+1)/(NT+1); c=np.mean(T[T>0]) if (T>0).any() else 1
    # tail: fit exponential of upper half for small p
    u=np.quantile(T,.7); sc=np.mean(T[T>u]-u); pt=.3*np.exp(-(t-u)/sc) if t>u else p
    return dict(sample=s,mu=mu,null=k,n=int(h.sum()),null_dev=r.fun,p_gof=np.mean(np.array(F)>=r.fun),dT=t,toy95=np.quantile(T,.95),p_toy=p,p_tail=pt,Z=norm.isf(pt),peak_n=n,mean=b.x[1],sig=b.x[2])
if __name__=='__main__':
    d=pool(); d=d[d.good]; A=[]
    for mu,c in(('mu',d.mu),('none',d.r_mu.isna())):
        for s in SM+['low','all']:
            q=d[c&(d.S.isin(SM) if s=='all' else d.S.str.startswith(s) if s=='low' else d.S==s)]
            for k in NULL: A.append((s,mu,k,H(q.mb),len(A)))
    with ProcessPoolExecutor(5) as e: R=pd.DataFrame(e.map(one,A,chunksize=1))
    R.to_csv(O+'peak_test.csv',index=False); print(R.round(4).to_string())
