"""a5.py -- residual on working channels: pass-2 median against live median; who is left"""
import numpy as np, sys
from live import *
C='/media/ucla/work/ntof_pass1/ana/ringing/cache/'
for run in ('run_145_stat090_0000','run_104_stat090_0003'):
  for feu,p in ((1,'x'),(2,'y')):
    z=np.load(f'{C}{run}_000_feu{feu}.npz'); A=z['A'].astype(np.float32); ms=z['ms']; r=Ref(A); nzf=np.maximum(z['noise'],3); N,ns,_=A.shape
    print(run,p,'late cm std per block',np.sqrt(np.diag(r.cov)).round(0),'corr to block 0',(r.cov[0]/np.sqrt(r.cov[0,0]*np.diag(r.cov))).round(2),'off 5/95',np.percentile(r.ped,[5,95]).round(0),'noise',np.percentile(r.noise,[5,50,95]).round(1))
    for lo,hi in ((1,3),(3,8),(8,12),(12,16),(16,20),(20,25),(25,30),(30,80)):
        ix=np.flatnonzero((ms>=lo)&(ms<hi))[:250]; a=[];b=[];cc=[];of=[]
        for i in ix:
            Pl=A[i]-np.repeat(np.median(A[i].reshape(ns,8,64),2),64,1); W,l,n=r.correct(A[i]-r.ped)
            a.append([(Pl/nzf).max(0).__gt__(5).sum(),(Pl/nzf).min(0).__lt__(-5).sum()]); Z=(W/r.noise)[:,l]; b.append([(Z.max(0)>5).sum(),(Z.min(0)<-5).sum()]); of.append(np.median(Z,0)); cc.append(l.sum())
        of=np.concatenate(of); a=np.array(a);b=np.array(b)
        print(f'  {lo}-{hi} working {np.mean(cc):.0f}; pass2: >5 med/mean {np.median(a[:,0]):.0f}/{a[:,0].mean():.0f} <-5 {np.median(a[:,1]):.0f}/{a[:,1].mean():.0f}; live: >5 {np.median(b[:,0]):.0f}/{b[:,0].mean():.0f} <-5 {np.median(b[:,1]):.0f}/{b[:,1].mean():.0f}; baseline/noise 5/50/95 {np.percentile(of,[5,50,95]).round(1)}')
