"""a4.py -- pedestal, noise and coupling from working channels; residual of the common-mode variants on working channels per ToF bin"""
import numpy as np, sys
from live import *
C='/media/ucla/work/ntof_pass1/ana/ringing/cache/'
for run in ('run_145_stat090_0000','run_104_stat090_0003'):
  for feu,p in ((1,'x'),(2,'y')):
    z=np.load(f'{C}{run}_000_feu{feu}.npz'); A=z['A'].astype(np.float32); ms=z['ms']; r=Ref(A); L=r.wn>r.thr
    print(run,p,'nfull',r.nfull,'never',r.never.sum(),'file ped - live ped: 5/50/95',np.percentile(-r.ped,[5,50,95]).round(1),'noise file/plain/beta median',np.median(z['noise']).round(1),np.median(r.noise_plain).round(1),np.median(r.noise_beta).round(1),
      'channels with file noise < 0.6 x working noise',(z['noise']<.6*r.noise_plain).sum())
    print('  beta percentiles',np.percentile(r.beta[~r.never],[2,10,25,50,75,90,98]).round(2),' spread per event',np.median(r.dist).round(3), 'residual rms>1.5x median:',(r.noise_beta>1.5*np.median(r.noise_beta)).sum())
    N,ns,_=A.shape
    for lo,hi in ((3,8),(8,12),(12,16),(16,20),(20,25),(25,30),(30,80)):
        ix=np.flatnonzero((ms>=lo)&(ms<hi))[:250]; o={k:[] for k in ('plain','blk','beta','fit')}; nl=[];blev=[]
        for i in ix:
            l=L[i]&~r.never; X=A[i]-r.ped; nl.append(l.mean()); blev.append(np.median(X,0)[l])
            Xb=X.reshape(ns,8,64); cp=np.median(A[i].reshape(ns,8,64),2); o['plain'].append((A[i]-np.repeat(cp,64,1))[:,l]/r.noise_plain[l])
            c=np.zeros((ns,8)); good=l&(np.abs(r.bg)>.3)
            g=np.median(X[:,good]/r.bg[good],1) if good.sum()>10 else np.zeros(ns)
            cb=np.zeros((ns,8)); 
            for b in range(8):
                k=np.flatnonzero(good[b*64:b*64+64]&(np.abs(r.beta[b*64:b*64+64])>.3))+b*64
                w=np.median(X[:,k]/r.beta[k],1) if len(k)>=8 else None
                cb[:,b]=w if w is not None else g*np.median(r.bg[b*64:b*64+64])
            CB=np.repeat(cb,64,1); o['blk'].append((X-CB)[:,l]/r.noise_plain[l]); R=X-CB*r.beta; o['beta'].append(R[:,l]/r.noise_beta[l])
        s=[]
        for k in ('plain','blk','beta'):
            q=o[k]; s.append(f"{k}: MAD {1.4826*np.median(np.abs(np.concatenate([x.ravel() for x in q]))):.2f} n>5 {np.median([(x.max(0)>5).sum() for x in q]):.0f} n<-5 {np.median([(x.min(0)<-5).sum() for x in q]):.0f}")
        bl=np.concatenate(blev); print(f'  {lo}-{hi} live {np.mean(nl):.2f} baseline of working ch 5/50/95 {np.percentile(bl,[5,50,95]).round(0)} | '+' | '.join(s))
