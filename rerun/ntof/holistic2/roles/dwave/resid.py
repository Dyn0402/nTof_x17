"""resid.py -- events in which the noisy group keeps its wave after live_cm: share against time, and with a repair (group censored when its residual rms is > 2.5 x normal)"""
import numpy as np,live_cm
for run in ('run_145_stat090_0000','run_104_stat090_0003'):
  for feu,p in ((1,'x'),(2,'y')):
    z=np.load(f'/media/ucla/work/ntof_pass1/ana/ringing/cache/{run}_000_feu{feu}.npz'); A=z['A'].astype(np.float32); ms=z['ms']; R=live_cm.Ref(A[:1500]); r=[];nb=[];wk=[]
    for a in A:
        W,b=R.correct(a); g=R.G[~b[R.G]]; r.append(np.median(W[:,g].std(0)/R.noise[g]) if len(g)>=5 else np.nan); nb.append(b[R.G].sum()); wk.append(len(g))
    r,nb,wk=map(np.array,(r,nb,wk))
    for lo,hi in ((16,26),(26,35),(35,80)):
        m=(ms>=lo)&(ms<hi); f=r[m]>2.5; print(run[:7],p,f'{lo}-{hi} ms, group of {len(R.G)}: median residual {np.nanmedian(r[m]):.2f} sigma, events > 2.5 sigma {f.mean():.4f}; of these with blocked group channels {(nb[m][f]>0).mean():.2f}, median blocked {np.median(nb[m][f]) if f.any() else 0:.0f}')
