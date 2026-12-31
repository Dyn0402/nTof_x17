"""narrow sample, residual spectrum + place of line 2 at the capsule plane: Geant4 x a + electrons with a slope drawn evenly in the gate at the same places x b"""
from p1 import *; from scipy.optimize import minimize; from scipy.stats import poisson
s=s[(s.h1.abs()<60)&s.cl2.abs().lt(.45)&s.ch2.abs().lt(.45)].copy(); g=pd.read_parquet('g4s.parquet'); g=g[(g.c1.abs()<20)&(g.h1.abs()<60)&g.arm2.isin(list('ACD'))&(g.cl2.abs()<.45)&(g.ch2.abs()<.45)]; g=g.assign(w=g.w*267.9/g.w.sum()); B=[0,.1,.2,.3,.4,.5,1]; rg=np.random.default_rng(5)
for a in ('ACD','A','C','D'):
    q=s[s.arm2.isin(list(a))]; h=g[g.arm2.isin(list(a))]; d=np.histogram(q[['ru2','rh2']].abs().max(axis=1),B)[0].astype(float); G=np.histogram(h[['ru2','rh2']].abs().max(axis=1),B,weights=h.w)[0]; F=np.zeros(6)
    for _ in range(40): F+=np.histogram(np.maximum((rg.uniform(-.5,.5,len(q))-q.cl2).abs(),(rg.uniform(-.5,.5,len(q))-q.ch2).abs()),B)[0]
    F/=F.sum(); f=lambda p:-poisson.logpmf(d,np.maximum(p[0]*G+p[1]*F,.05)).sum(); m=minimize(f,[1,20],method='Nelder-Mead',options=dict(maxiter=4000)); mu=m.x[0]*G+m.x[1]*F; J=np.stack([G,F]); C=np.linalg.inv((J[:,None]*J[None]/mu).sum(-1)); print(a,'n %d, Geant4 %.0f x %.2f +- %.2f, even slopes %.0f +- %.0f, chi2 %.1f/4'%(d.sum(),G.sum(),m.x[0],C[0,0]**.5,m.x[1],C[1,1]**.5,((d-mu)**2/mu).sum()))
