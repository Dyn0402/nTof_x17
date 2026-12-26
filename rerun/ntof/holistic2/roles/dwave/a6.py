import numpy as np
from live import *
C='/media/ucla/work/ntof_pass1/ana/ringing/cache/'
import json
osc=json.load(open(C+'../d_osc_channels.json'))['common']
for run in ('run_145_stat090_0000','run_104_stat090_0003'):
  for feu,p in ((1,'x'),(2,'y')):
    z=np.load(f'{C}{run}_000_feu{feu}.npz'); A=z['A'].astype(np.float32); ms=z['ms']; r=Ref(A); N,ns,_=A.shape
    F=np.flatnonzero(r.full); tr,te=F[::2],F[1::2]
    def cm(i): X=A[i]-r.ped; c=np.median(X.reshape(len(X),ns,8,64),3); return X,np.repeat(c,64,2)
    X,CB=cm(tr); beta=np.median((X*CB).sum(1)/np.maximum((CB**2).sum(1),1),0)
    X2,CB2=cm(te); R0=X2-CB2; R1=X2-beta*CB2; n0=1.4826*np.median(np.abs(R0),(0,1)); n1=1.4826*np.median(np.abs(R1),(0,1))
    # rank-2: leading residual component common to noisy channels
    hi=np.flatnonzero((n0>30)&~r.never); print(run,p,'noisy ch (>30 ADC)',len(hi),hi.tolist()); print('  noise plain',n0[hi].round(0).astype(int).tolist()); print('  noise beta ',n1[hi].round(0).astype(int).tolist()); print('  beta',beta[hi].round(1).tolist())
    M=R1[:,:,hi]
    if len(hi)>3:
        u,s,vt=np.linalg.svd(M.reshape(-1,len(hi)),full_matrices=False); V=vt[0]; print('  rank-1 share of residual',(s[0]**2/(s**2).sum()).round(2),'rank2',(s[1]**2/(s**2).sum()).round(2))
        # leave-one-out template: t = sum_k V_k M_k / sum V_k^2 without channel j
        T=M@V; P=np.stack([M[:,:,j]-V[j]*(T-V[j]*M[:,:,j])/(1-V[j]**2) for j in range(len(hi))],2); print('  noise after leave-one-out template',(1.4826*np.median(np.abs(P),(0,1))).round(0).astype(int).tolist())
    print('  all other channels noise plain/beta',np.median(n0[n0<=30]).round(1),np.median(n1[n0<=30]).round(1),' old osc list: file noise',np.median(np.maximum(z['noise'],3)[osc[p]['channels']]).round(1),'working noise',np.percentile(n0[osc[p]['channels']],[10,50,90]).round(1))
