"""a8.py -- phase coherence of D's common mode: between blocks, x-y, consecutive triggers; frequency; working channels only"""
import numpy as np,live_cm
C='/media/ucla/work/ntof_pass1/ana/ringing/cache/'
for run in ('run_145_stat090_0000','run_104_stat090_0003'):
    c={};m={}
    for feu,p in ((1,'x'),(2,'y')):
        z=np.load(f'{C}{run}_000_feu{feu}.npz'); A=z['A'].astype(np.float32); r=live_cm.Ref(A); ev=z['ev']; o={}
        for i in range(len(A)):
            X=A[i]-r.ped; l=(live_cm.dnoise(X)>r.thr)&~r.never; B=X.reshape(20,8,64); lb=l.reshape(8,64); o[int(ev[i])]=np.stack([np.median(B[:,b,lb[b]],1) if lb[b].sum()>=8 else np.full(20,np.nan) for b in range(8)],1)
        c[p]=o; m=dict(zip(ev.astype(int),z['ms']))
    def cc(a,b): a=a-a.mean();b=b-b.mean(); return (a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum()+1e-9)
    ev=sorted(set(c['x'])&set(c['y'])); bx,by=5,6   # blocks that recover first in x / last block in y
    for lo,hi in ((8,16),(16,22),(22,30),(30,80)):
        e=[k for k in ev if lo<=m[k]<hi]; X=[c['x'][k] for k in e]; Y=[c['y'][k] for k in e]
        amp=[np.nanmedian(q.std(0)) for q in X]; ampy=[np.nanmedian(q.std(0)) for q in Y]
        with np.errstate(all='ignore'):
            bbx=[cc(q[:,4],q[:,5]) for q in X]; bby=[cc(q[:,6],q[:,7]) for q in Y]; xy=[cc(x[:,4],y[:,7]) for x,y in zip(X,Y)]; nx=[cc(X[i][:,4],X[i+1][:,4]) for i in range(len(X)-1)]
            f=np.fft.rfftfreq(400,.06); pk=[f[8+np.abs(np.fft.rfft((q[:,4]-q[:,4].mean())*np.hanning(20),400))[8:].argmax()] for q in X if np.isfinite(q[:,4]).all()]
        print(run[:7],f'{lo}-{hi} ms: rms x {np.nanmedian(amp):.0f} y {np.nanmedian(ampy):.0f} ADC | block-block x {np.nanmedian(bbx):.2f} y {np.nanmedian(bby):.2f} | x-y {np.nanmedian(xy):.2f} (|r| {np.nanmedian(np.abs(xy)):.2f}) | next trigger |r| {np.nanmedian(np.abs(nx)):.2f} mean {np.nanmean(nx):.2f} | period {1e3/np.median(pk):.0f} ns')
