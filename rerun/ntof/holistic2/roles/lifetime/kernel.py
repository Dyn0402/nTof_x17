"""kernel.py -- decay curve after ONE nominal pulse, without assuming a lifetime: counts in windows without protons regressed on the protons delivered in lag bins (0.3 s ... 25 min) -> kernel.npz, kernel.csv. Then sum of exponentials with free lifetimes fitted to the curve with its full covariance."""
from slow import *
from scipy.optimize import least_squares
t,q,span,W=load(); I=np.load('slow_idx.npz'); s=I['ok']; tw=W['t'][s]; run=W['run'][s]; u,G=np.unique(run,return_inverse=True); cnt=np.bincount(G); G=np.where(cnt[G]>=30,G,len(u)); G=np.unique(G,return_inverse=True)[1]
lag=np.array([.3,1.5,3,6,12,25,50,100,200,400,700,1100,1500]); cq=np.r_[0,np.cumsum(q)]; F=lambda x:cq[np.searchsorted(t,x)]
X=np.stack([F(tw-a)-F(tw-b) for a,b in zip(lag[:-1],lag[1:])],1); mid=np.sqrt(lag[1:]*lag[:-1])
def full(y):
    n=G.max()+1; c=np.bincount(G,y,n)/np.bincount(G,minlength=n); w=np.maximum(c[G],1e-3); y=y.astype(float)
    for _ in range(8):
        W_=1/w; sw=np.bincount(G,W_,n); m=lambda v:np.bincount(G,W_*v,n)/sw; Xm=np.stack([m(X[:,k]) for k in range(X.shape[1])],1); ym=m(y); Xd=(X-Xm[G])*.08; C=np.linalg.inv((Xd*W_[:,None]).T@Xd); b=C@((Xd*W_[:,None]).T@(y-ym[G])); w=np.maximum(ym[G]+Xd@b,1e-3)
    c2=((y-w)**2/w).sum()/(len(y)-n-X.shape[1]); return b,C*max(c2,1),c2
YS={'walls 0.11-3 MeV':W['SW'].sum((1,2)),'plastic 1-4.5 MeV':W['SP'][:,:,2:9].sum((1,2)),'plastic 1.3-2.5 MeV':W['SP'][:,:,(EP[:-1]>=1.29)&(EP[1:]<=2.51)].sum((1,2)),'triggers':W['nt']}; out={}; rows=[]
def avg(tau): return tau*(np.exp(-lag[:-1]/tau)-np.exp(-lag[1:]/tau))/np.diff(lag)
for nm,y in YS.items():
    b,C,c2=full(y[s]); out[nm+'|b']=b; out[nm+'|C']=C; e=np.sqrt(np.diag(C)); print(nm,'chi2/dof %.2f'%c2); print(' ',' '.join(f'{m:.0f}s:{x:.2f}+-{z:.2f}' for m,x,z in zip(mid,b,e)))
    Lc=np.linalg.cholesky(np.linalg.inv(C))
    for free in((0,0),(0,1),(1,1)):
        def r(p): return Lc.T@(b-abs(p[0])*avg(np.exp(p[1]) if free[1] else T28)-p[2]*avg(np.exp(p[3]) if free[0] else T16)-p[4]*avg(T8))
        fr=[0,2,4]+([1] if free[1] else [])+([3] if free[0] else []); p0=np.array([b[8]*2,np.log(T28),max(b[3],.1),np.log(T16),max(b[0],0)])
        def g(x): p=p0.copy(); p[fr]=x; return r(p)
        o=least_squares(g,p0[fr]); p=p0.copy(); p[fr]=o.x; cv=np.linalg.pinv(o.jac.T@o.jac); se=np.zeros(5); se[fr]=np.sqrt(np.diag(cv)); rows.append(dict(rate=nm,T16_free=free[0],T28_free=free[1],A28=abs(p[0]),e28=se[0],T28=np.exp(p[1]),eT28=np.exp(p[1])*se[1],A16=p[2],e16=se[2],T16=np.exp(p[3]),eT16=np.exp(p[3])*se[3],A8=p[4],e8=se[4],chi2=2*o.cost,ndf=len(b)-len(fr)))
b4=[]
X4=np.stack([index(tw,t,q,z) for z in(T8,T16,T28,4000.)],1)
for nm,y in YS.items(): bb=poisg(y[s],G,X4); b4.append(dict(rate=nm,A8=bb[0][0],A16=bb[0][1],A28=bb[0][2],A48=bb[0][3],e8=bb[1][0],e16=bb[1][1],e28=bb[1][2],e48=bb[1][3]))
pd.DataFrame(b4).to_csv('kernel_amp.csv',index=False); print(pd.DataFrame(b4).round(3).to_string())
R=pd.DataFrame(rows); R.to_csv('kernel.csv',index=False); print(R.round(2).to_string()); np.savez('kernel.npz',lag=lag,mid=mid,**{k.replace(' ','_').replace('|','__'):v for k,v in out.items()})
