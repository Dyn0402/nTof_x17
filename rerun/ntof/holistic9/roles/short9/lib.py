import numpy as np
LIVE=(7.95e7-2e5)/1e9; ll=np.log(2)
z=np.load('w.npz'); run,t,W,B,EB,EW=[z[k] for k in('run','t','W','B','EB','EW')]; n=z['n']
_l=np.load('log.npz'); LT,LQ,LM=_l['T'],_l['Q'],_l['m']
HL=dict(Li=.839,N16=7.13,Al=2.245*60,m18=18*60.,Mg=9.458*60,Mn=2.579*3600,Na=14.96*3600)
def lists(kind,seed=0):
    if kind=='log': return LT,LQ
    if kind=='daq': return LT[LM],LQ[LM]
    if kind=='ded': return LT[LQ>.8],LQ[LQ>.8]
    if kind=='par': return LT[LQ<=.8],LQ[LQ<=.8]
_c={}
def idx(T12,kind='log',nc=False):
    k=(round(T12,4),kind if isinstance(kind,str) else 0)
    if not nc and isinstance(kind,str) and k in _c: return _c[k]
    tau=T12/ll; TT,QQ=lists(kind) if isinstance(kind,str) else kind; s=np.empty(len(TT)); v=0.; l=TT[0]; dec=np.exp(-np.diff(TT,prepend=TT[0])/tau); 
    for i,(d,q) in enumerate(zip(dec.tolist(),QQ.tolist())): v=v*d+q; s[i]=v
    j=np.searchsorted(TT,t-.05)-1; r=np.where(j>=0,s[np.maximum(j,0)]*np.exp(-np.minimum((t-TT[np.maximum(j,0)])/tau,700)),0.)/tau*LIVE
    if isinstance(kind,str): _c[k]=r
    return r
def fit(y,X,G=None,n=15):
    G=np.zeros(len(y),int) if G is None else G; u,g=np.unique(G,return_inverse=True); A=np.zeros((len(y),X.shape[1]+len(u))); A[:,:X.shape[1]]=X; A[np.arange(len(y)),X.shape[1]+g]=1; m=np.full(len(y),max(y.mean(),.01))
    for _ in range(n): w=A/m[:,None]; C=np.linalg.pinv(w.T@A); b=C@(w.T@y); m=np.maximum(A@b,.003)
    dev=2*(m-y+np.where(y>0,y*np.log(np.maximum(y,1e-9)/m),0)).sum(); return b,np.sqrt(np.diag(C)),dev,m
def Yw(a,b,g=slice(None)): i,j=np.searchsorted(EW,[a-1e-6,b-1e-6]); return W[:,g,i:j].sum((1,2)).astype(float)
def Yb(a,b,g=slice(None)): i,j=np.searchsorted(EB,[a-1e-6,b-1e-6]); return B[:,g,i:j].sum((1,2)).astype(float)
BAD=((run>=224588)&(run<=224596)); j=np.searchsorted(LT,t-.05)-1; last=t-LT[np.maximum(j,0)]; lq=LQ[np.maximum(j,0)]
nxt=LT[np.minimum(j+1,len(LT)-1)]-t
nb=B[:,:,3:].sum((1,2)); OK=(t>1e6)&~BAD&(last>1.1)&(nb<100)&(nxt>.09); RND=np.isin(run,(224622,224627,224658))
