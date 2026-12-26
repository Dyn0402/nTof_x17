"""a1.py -- where, how large, how coherent: D's wave per ToF bin (cached 4000 events of three tags)."""
import numpy as np, json, sys
C='/media/ucla/work/ntof_pass1/ana/ringing/cache/'
osc=json.load(open(C+'../d_osc_channels.json'))['common']
E=[1,3,5,8,12,16,20,25,30,50,80]
for run in ('run_145_stat090_0000','run_104_stat090_0003','run_139_stat090_0003'):
  for feu,p in ((1,'x'),(2,'y')):
    z=np.load(f'{C}{run}_000_feu{feu}.npz'); A=z['A'].astype(np.float32); ms=z['ms']; nz=np.maximum(z['noise'],1)
    N,ns,_=A.shape; B=A.reshape(N,ns,8,64); c=np.median(B,3); R=(B-c[...,None]).reshape(N,ns,512)
    o=np.array(osc[p]['channels']); rest=np.setdiff1d(np.arange(512),o)
    print(run,p,'n osc',len(o),'noise(file MAD) osc median',np.median(nz[o]).round(1),'rest',np.median(nz[rest]).round(1))
    # leading time component per event from osc channels
    for lo,hi in zip(E[:-1],E[1:]):
        m=np.flatnonzero((ms>=lo)&(ms<hi)); 
        if len(m)<20: continue
        X=R[m][:,:,o]; u,s,vt=np.linalg.svd(X,full_matrices=False); f1=(s[:,0]**2/(s**2).sum(1)); f2=(s[:,1]**2/(s**2).sum(1))
        rms=np.median(X.std(1)); V=vt[:,0]; V=V*np.sign(V@np.median(np.abs(V),0)*1)[:,None] if 0 else V
        M=np.abs(V@V.T); st=np.median(M[np.triu_indices(len(m),1)])
        U=u[:,:,0]; sp=np.abs(np.fft.rfft(U*np.hanning(ns),400,axis=1)).mean(0); fr=np.fft.rfftfreq(400,60e-3); fp=fr[8:][sp[8:].argmax()]
        npos=((R[m]/nz).max(1)>5); nneg=((R[m]/nz).min(1)<-5)
        print(f'{lo:3d}-{hi:3d} n{len(m):5d} rms_osc {rms:6.1f} rms_rest {np.median(R[m][:,:,rest].std(1)):5.1f} cm {np.median(c[m].std(1)):5.1f} r1 {np.median(f1):.2f} r2 {np.median(f2):.2f} pattern-stab {st:.2f} f {fp:.2f} pos osc {np.median(npos[:,o].sum(1)):.0f} pos rest {np.median(npos[:,rest].sum(1)):.0f} neg osc {np.median(nneg[:,o].sum(1)):.0f} neg rest {np.median(nneg[:,rest].sum(1)):.0f}')
