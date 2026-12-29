"""f28.py -- amplitude of 28Al per nominal pulse: weighted regression of window counts on activity indices. -> f28.csv"""
import numpy as np,pandas as pd
z=np.load('d28.npz'); run,t,H,on,Q,EB=[z[k] for k in('run','t','H','on','Q','EB')]; k=(t>1e6)&(H.sum((1,2))<60); run,t,H,on=run[k],t[k],H[k],on[k]; LIVE=.0799
tq,q=Q[:,0],Q[:,1]
def idx(tau):
    S=np.empty(len(tq)); v=0.; l=tq[0]
    for i in range(len(tq)): v=v*np.exp(-(tq[i]-l)/tau)+q[i]; l=tq[i]; S[i]=v
    j=np.searchsorted(tq,t-.3)-1; return np.where(j>=0,S[np.maximum(j,0)]*np.exp(-np.minimum((t-tq[np.maximum(j,0)])/tau,700)),0)
T28=194.33; I={x:idx(x) for x in(1.21,10.29,T28,818.,6330.,13390.)}   # 8Li,16N,28Al,27Mg,41Ar(6580)~,56Mn
# coverage: seconds since start of run with pulses; need known history of 25 min -> protons recorded: use last 1500 s contain > .8 of expected if inside beam
from collections import Counter
rs=np.load('d28.npz')['Q']; 
gap=np.diff(tq); big=np.flatnonzero(gap>120)
lastgap=np.array([tq[np.searchsorted(tq,x)-1] for x in t]); 
def fit(y,X,G):
    n=G.max()+1; C=np.zeros((len(y),n)); C[np.arange(len(y)),G]=1; A=np.c_[X,C]*LIVE; w=np.full(len(y),max(y.mean(),.01))
    for _ in range(8): M=(A/w[:,None]).T@A; b=np.linalg.pinv(M)@((A/w[:,None]).T@y); w=np.maximum(A@b,.005)
    c=((y-w)**2/w).sum()/(len(y)-A.shape[1]); return b,np.sqrt(np.diag(np.linalg.pinv(M))),c
E_=[(.6,1),(1,1.3),(1.3,1.6),(1.6,2),(2,2.5),(2.5,4.5),(1,4.5),(1.2,1.6)]; R=[]
def go(lab,s,comps,groups):
    u,G=np.unique(groups[s],return_inverse=True)
    for a,b in E_:
        i,j=np.searchsorted(EB,[a-1e-6,b-1e-6]); y=H[s][:,:,i:j].sum((1,2)).astype(float); X=np.stack([I[c][s] for c in comps],1); p,e,c=fit(y,X,G); m=comps.index(T28); R.append(dict(sel=lab,E=f'{a}-{b}',n28=p[m]*T28,e28=e[m]*T28,nlong=p[-1]*comps[-1],elong=e[-1]*comps[-1],const=p[len(comps):].mean(),chi2=c,nw=s.sum()))
off=~on; era=np.where(off&(run<224620),1,np.where(off,2,0)); inbeam=on.copy()
one=np.zeros(len(t),int)
print('windows inside beam',on.sum(),'index range',np.percentile(I[T28][on],[1,10,50,90,99]).round(1))
go('all, one constant',np.ones(len(t),bool),[1.21,10.29,T28,818.,13390.],one)
go('inside beam, one constant',on,[1.21,10.29,T28,818.],one)
cnt=Counter(run.tolist()); g=np.array([r if cnt[r]>=30 else 0 for r in run]); go('inside beam, const per run',on,[1.21,10.29,T28],g)
go('beam first half',on&(run<224600),[1.21,10.29,T28,818.],one); go('beam second half',on&(run>=224600),[1.21,10.29,T28,818.],one)
R=pd.DataFrame(R); R.to_csv('f28.csv',index=False); print(R.round(2).to_string())
s=on; y=H[s][:,:,4:39].sum((1,2)); x=I[T28][s]; 
for lo,hi in((0,1),(1,5),(5,15),(15,30),(30,45),(45,60),(60,80),(80,200)): m=(x>=lo)&(x<hi); print(lo,hi,m.sum(),'index %.1f'%x[m].mean() if m.any() else '','rate 1-4.5 %.1f +- %.1f Hz'%(y[m].mean()/LIVE,(y[m].sum()+1)**.5/m.sum()/LIVE) if m.any() else '')
m=~on; print('beam off rate',H[m][:,:,4:39].sum()/m.sum()/LIVE)
