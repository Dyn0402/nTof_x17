"""miniml.py -- small isolation forest and k-means (numpy), since scikit-learn is not in the repo's environment."""
import numpy as np
from scipy.cluster.vq import kmeans2
class StandardScaler:
    def fit(s,X): X=np.asarray(X,float); s.m=np.median(X,0); s.s=np.maximum((np.quantile(X,.84,0)-np.quantile(X,.16,0))/2,.15*X.std(0)+1e-6); return s
    def transform(s,X): return (np.asarray(X,float)-s.m)/s.s
def _c(n): return 2*(np.log(max(n-1,1))+.5772)-2*(n-1)/n if n>2 else (1. if n==2 else 0.)
class IsolationForest:
    def __init__(s,n=200,max_samples=2048,random_state=0,**k): s.n,s.m,s.r=n,max_samples,np.random.default_rng(random_state)
    def _t(s,X,d,L):
        if d>=L or len(X)<=1: return _c(len(X))+d
        f=s.r.permutation(X.shape[1])
        for j in f:
            a,b=X[:,j].min(),X[:,j].max()
            if b>a: break
        else: return _c(len(X))+d
        c=s.r.uniform(a,b); m=X[:,j]<c; return (j,c,s._t(X[m],d+1,L),s._t(X[~m],d+1,L))
    def fit(s,X): L=int(np.ceil(np.log2(s.m)))+4; s.T=[s._t(X[s.r.choice(len(X),s.m,replace=False)],0,L) for _ in range(s.n)]; s.cn=_c(s.m); return s
    def score_samples(s,X):
        o=np.zeros(len(X))
        def go(t,i):
            if not isinstance(t,tuple): o[i]+=t; return
            m=X[i,t[0]]<t[1]
            if m.any(): go(t[2],i[m])
            if (~m).any(): go(t[3],i[~m])
        for t in s.T: go(t,np.arange(len(X)))
        return -2.**(-o/s.n/s.cn)
class KMeans:
    def __init__(s,k,n_init=5,random_state=0): s.k,s.r=k,random_state
    def fit(s,X): s.c=kmeans2(X,s.k,minit='++',seed=s.r,iter=60)[0]; return s
    def predict(s,X): return ((X[:,None]-s.c[None])**2).sum(2).argmin(1)
