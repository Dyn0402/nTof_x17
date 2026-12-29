"""toy2.py -- closure of shape2 on toys (2 per bar and gain), before the data values are printed"""
from shape2 import *; import time; rng=np.random.default_rng(1); t0=time.time()
for i in range(8):
    f=Fit(hist(ED,SL,i),cosm(ED,i),NB,ED,SL,i).run(); print(i,f'data chi2 {f.chi:.0f}/{f.ndf}',f'{time.time()-t0:.0f}s',end=' ')
    for gi in (0,-.5):
        p=f.p.copy(); j=f.nB+f.nC+2*(f.ns-1)+1; p[j:j+5]=gi; m=f.mu(p); Z=[Fit(rng.poisson(m).astype(float),f.cos,NB,ED,SL,i).run() for _ in range(5)]; q=np.array([(z.g-gi)/np.sqrt(np.diag(z.Vg)) for z in Z]); print(f'| in {gi}: mean out',np.round(np.mean([z.g for z in Z],0),2),'pull rms %.2f'%q.std(),'err',np.round(np.sqrt(np.diag(Z[0].Vg)),2),end=' ')
    print(flush=True)
