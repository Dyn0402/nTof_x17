"""a7_dt0.py -- unrelated share of the late pairs from the time difference of the two tracks alone.  Prompt template = beam-off cosmic pairs; broad template = 5.5-9 ms pairs minus their own (constant) part.  Pairs > 24 mm apart."""
from lib import *; from scipy.optimize import minimize
B=pd.read_parquet('cache/pairs_beam.parquet'); C=pd.read_parquet('cache/pairs_cosmic.parquet'); nB=pd.read_parquet('cache/counts_beam.parquet'); e=np.array([-900,-200,-150,-100,-60,-30,0,30,60,100,150,200,900]); own={'A':.448e-2*.92,'C':.397e-2*.95}; out=[]
for a in 'AC':
    h=lambda d:np.histogram(d.t02-d.t01,e)[0].astype(float); b=B[(B.arm==a)&(B.sep>24)]; c=h(C[(C.arm==a)&(C.sep>24)]); early=(b.ms>5.5)&(b.ms<9); Ne=((nB.arm==a)&(nB.ms>5.5)&(nB.ms<9)).sum(); br=h(b[early]); p=c/c.sum(); br2=np.maximum(br-own[a]*Ne*p,.5); fr=br2/br2.sum()
    for lo,hi in ((9,12),(12,16),(16,25),(25,76),(25,40),(40,76)):
        d=h(b[(b.ms>=lo)&(b.ms<hi)]); N=((nB.arm==a)&(nB.ms>=lo)&(nB.ms<hi)).sum(); n=d.sum(); nll=lambda x:-(d*np.log((1-x)*p+x*fr)).sum(); xs=np.linspace(-.3,1.2,1501); L=np.array([nll(x) if ((1-x)*p+x*fr>0).all() else 1e9 for x in xs]); i=L.argmin(); ok=xs[L<L[i]+.5]; m=n*((1-xs[i])*p+xs[i]*fr)
        out.append(dict(arm=a,win=f'{lo}-{hi}',pairs=int(n),unrelated=xs[i],lo_=ok[0],hi_=ok[-1],prompt_pct=100*n*(1-xs[i])/N,unrel_pct=100*n*xs[i]/N,chi2=((d-m)**2/np.maximum(m,1)).sum()))
O=pd.DataFrame(out); print(O.round(3).to_string()); O.to_csv('dt0_fit.csv',index=False)
