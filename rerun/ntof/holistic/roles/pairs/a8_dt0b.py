"""a8_dt0b.py -- as a7, but the unrelated template does not use same-chamber pairs: t0 of tracks in a chamber whose own wall and plastic are silent while another arm fired (5.5-9 ms; >90 % unrelated),
minus the t0 of tracks whose own arm fired.  Prompt template: beam-off cosmic pairs.  Also: the rate of such unrelated tracks per trigger against time."""
from lib import *
sg=load([f'{k}_{x}' for k in('wall','plastic','coinc') for x in 'ABCD']+['x_local','y_local','dca_source_mm','q_total'],arms='AC',lo=5); sg['t0']=(sg.x_t0+sg.y_t0)/2
B=pd.read_parquet('cache/pairs_beam.parquet'); C=pd.read_parquet('cache/pairs_cosmic.parquet'); nB=pd.read_parquet('cache/counts_beam.parquet'); e=np.array([-900,-200,-150,-100,-60,-30,0,30,60,100,150,200,900]); out=[]; rng=np.random.default_rng(5)
for a in 'AC':
    s=sg[sg.arm==a]; oth=[x for x in 'ABCD' if x!=a]; own=s['wall_'+a]|s['plastic_'+a]; o=s[[f'coinc_{x}' for x in oth]].any(axis=1); U=s[~own&o&(s.ms>5.5)&(s.ms<9)]; P=s[s['coinc_'+a]&(s.ms>25)]
    print(a,'unrelated sample',len(U),'t0 pct',U.t0.quantile([.05,.25,.5,.75,.95]).round(0).tolist(),'triggered',P.t0.quantile([.05,.25,.5,.75,.95]).round(0).tolist())
    h=lambda x:np.histogram(x,e)[0].astype(float); t=rng.choice(U.t0,400000)-rng.choice(P.t0,400000); t*=rng.choice([-1,1],400000); br=h(t)/4e5
    c=h((lambda d:d.t02-d.t01)(C[(C.arm==a)&(C.sep>24)])); p=c/c.sum(); print('   template broad',br.round(3),'prompt',p.round(3)); b=B[(B.arm==a)&(B.sep>24)]; b2=B[(B.arm==a)&(B.sep<=24)]
    for lo,hi in ((5,6),(6,8),(8,10),(10,12),(12,14),(14,16),(16,20),(20,25),(12,25),(25,76)):
        m0=(b.ms>=lo)&(b.ms<hi); d=h((b.t02-b.t01)[m0]); N=((nB.arm==a)&(nB.ms>=lo)&(nB.ms<hi)).sum(); n=d.sum(); xs=np.linspace(-.3,1.3,1601); L=np.array([-(d*np.log((1-x)*p+x*br)).sum() if ((1-x)*p+x*br>0).all() else 1e9 for x in xs]); i=L.argmin(); ok=xs[L<L[i]+.5]; m=n*((1-xs[i])*p+xs[i]*br); cl=((b2.ms>=lo)&(b2.ms<hi)).sum(); s0=(ok[-1]-ok[0])/2
        out.append(dict(arm=a,win=f'{lo}-{hi}',N=N,pairs=int(n),unrelated=xs[i],err=s0,prompt=100*n*(1-xs[i])/N+100*cl/N,prompt_err=100*np.hypot(n*s0,np.sqrt(n))/N,unrel=100*n*xs[i]/N,close=100*cl/N,chi2=((d-m)**2/np.maximum(m,1)).sum()))
O=pd.DataFrame(out); print(O.round(3).to_string()); O.to_csv('dt0_fit_b.csv',index=False)
