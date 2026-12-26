"""est.py -- the estimator of `early` (steepest fall of the log spectrum in 12 % wide log bins, weights = slope^2) applied to the simulated 2.223, 0.478 and 0.662 MeV steps for several resolutions: apparent / true edge"""
from ll import *; rng=np.random.default_rng(2); AE=np.geomspace(1.5,3000,67)/45.
A=np.sqrt(AE[1:-1]*AE[1:-1]); hp=np.concatenate([bars(sim('h_plas')[0]),bars(sim('h_liq')[0])]); hd=bars(sim('hard_board','hard_front')[0]) if len(sim('hard_front')[0]) else None
import sys
for nm,x,e in(('H 1.99',hp,1.99),('0.478 (B4C)',bars(sim('b_cap')[0]) if len(sim('b_cap')[0]) else hp[:0],.311)):
    if len(x)<100: continue
    for r in(.0,.05,.1,.2,.25,.3,.35):
        o=[]
        for sh in np.linspace(0,1,8,endpoint=False):
            ed=AE*(AE[1]/AE[0])**sh; h=sum(np.histogram(smear(light(x),rng.normal(size=len(x)),r,0),ed)[0] for _ in range(3)).astype(float)/3; tail=.12*len(x)*np.diff(np.log(ed))*np.exp(-ed[1:]/2.5) if e>1 else 0
            y=np.log(np.maximum(h+tail,1)); d=np.diff(y); c=ed[1:-1]; s=(c>e*.75)&(c<e*1.35); w=np.clip(-d[s],0,None)**2; o.append(np.exp((np.log(c[s])*w).sum()/w.sum())/e)
        print(nm,'res/sqrt(E)',r,'apparent/true edge %.3f +- %.3f'%(np.mean(o),np.std(o)))
