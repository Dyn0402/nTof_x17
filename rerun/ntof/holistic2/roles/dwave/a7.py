"""a7.py -- second common mode of the noisy channels: residual noise, rank 1 against rank 2 (robust template = median over the group of M_k/V_k, V fixed per file); learned on even, quoted on odd events"""
import numpy as np, live_cm
C='/media/ucla/work/ntof_pass1/ana/ringing/cache/'
for run in ('run_145_stat090_0000','run_104_stat090_0003','run_139_stat090_0003'):
  for feu,p in ((1,'x'),(2,'y')):
    z=np.load(f'{C}{run}_000_feu{feu}.npz'); A=z['A'].astype(np.float32); r=live_cm.Ref(A); wn=live_cm.dnoise(A); full=(wn>r.thr)[:,~r.never].mean(1)>.97; F=np.flatnonzero(full)
    W=np.stack([r.correct(A[i])[0] for i in F]); tr,te=W[::2],W[1::2]
    q=1.4826*np.median(np.abs(tr),(0,1)); G=np.flatnonzero((q>1.6*np.median(q))&~r.never&(q<200)); n0=1.4826*np.median(np.abs(te),(0,1)); tot=te
    s=[f'{run} {p} group {len(G)}: rank1 {np.median(n0[G]):.0f}']
    for rank in (1,2):
        M=np.clip(tr[:,:,G].reshape(-1,len(G)),-6*q[G],6*q[G]); 
        if rank==1: X,Xt=tr.copy(),te.copy()
        qq=1.4826*np.median(np.abs(X),(0,1))[G]; M=np.clip(X[:,:,G].reshape(-1,len(G)),-5*qq,5*qq)/qq; _,_,vt=np.linalg.svd(M[:40000],full_matrices=False); V=vt[0]*qq; k=np.abs(vt[0])>.4*np.abs(vt[0]).max()
        for Y in (X,Xt): Y[:,:,G]-=np.median(Y[:,:,G[k]]/V[k],2)[...,None]*V
        n=1.4826*np.median(np.abs(Xt),(0,1)); s.append(f'+template {rank} (from {k.sum()} ch) {np.median(n[G]):.0f}')
    print(' '.join(s), 'worst/best',np.percentile(n[G],[10,90]).round(0))
