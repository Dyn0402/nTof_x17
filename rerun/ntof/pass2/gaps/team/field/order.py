"""Water of D against C and A, foil (electrodes = collected) vs sharp loss (electrodes 29.6). MC over systematics; then time dependence in geometry's 8 water bins."""
import numpy as np,pandas as pd,gaslib as G
from scipy.optimize import least_squares
rng=np.random.default_rng(2); T=pd.read_csv('../geometry/t4_T.csv'); P=T.groupby(['arm','bin']).agg(T=('T','mean'),e=('e',lambda e:np.sqrt((e**2).sum())/2)).unstack(0)
TT={a:P['T'][a].to_numpy()/r for a,r in (('A',.964),('C',.976),('D',.964))}; eT={a:P['e'][a].to_numpy() for a in 'ACD'}; print(P.round(1).to_string())
_g=np.linspace(0,1.6,161); _E=np.linspace(200,300,101); tab=np.array([G.v(_E,w) for w in _g])
def wat(v,E): 
    j=(E-200); i=int(np.clip(np.floor(j),0,99)); c=tab[:,i]*(1-j+i)+tab[:,i+1]*(j-i); return np.interp(-v,-c,_g)
n=6000; out={k:[] for k in ('T foil','T loss','v foil','v loss')}; step={'T':[],'v':[]}
mT={a:np.average(TT[a]) for a in 'ACD'}
for _ in range(n):
    s=rng.normal(1,.01); k=rng.normal(1,.01); gA=rng.normal(28.2,.4); gC=rng.uniform(28.0,29.4); gc=rng.normal(26.5,.7); ge=rng.normal(29.6,.3); R=lambda:rng.normal(1,.007)
    E=lambda g:7000/g*s
    wC=wat(k*gC/mT['C']*1e3*R(),E(gC)); wA=wat(k*gA/mT['A']*1e3*R(),E(gA)); vD=k*gc/mT['D']*1e3*R(); out['T foil'].append(wat(vD,E(gc))-wC); out['T loss'].append(wat(vD,E(ge))-wC); step['T'].append((wC-wA)/2)
    # route with v_ang: common line scale .5 %, private 2 % D (2 % offset freedom) and 1 % C; gap only sets E
    vC=k*29.8*rng.normal(1,.01); vA=k*38.3*rng.normal(1,.01); vD=k*29.9*rng.normal(1,.02); wC=wat(vC,E(gC)); wA=wat(vA,E(gA)); out['v foil'].append(wat(vD,E(gc))-wC); out['v loss'].append(wat(vD,E(ge))-wC); step['v'].append((wC-wA)/2)
for q in 'Tv':
    s=np.array(step[q]); print(f'{q} route: step (wC-wA)/2 = {s.mean():.3f}+-{s.std():.3f}')
    for h in ('foil','loss'):
        d=np.array(out[f'{q} {h}']); r=d/s; print(f'   {h}: w_D-w_C = {d.mean():+.3f} +- {d.std():.3f} %, P(D wetter than C) {np.mean(d>0):.3f}; in units of the mean step {np.median(r):+.2f} (+{np.quantile(r,.84)-np.median(r):.2f} -{np.median(r)-np.quantile(r,.16):.2f})')
    # likelihoods of the two hypotheses given a prior on the step r
    for lab,lo,hi in (('0<r<1.5',0,1.5),('0<r<0.5',0,.5),('r=1+-.3',.7,1.3)):
        L=[np.mean((np.array(out[f'{q} {h}'])/s>lo)&(np.array(out[f'{q} {h}'])/s<hi)) for h in ('foil','loss')]; print(f'      Bayes factor foil:loss for {lab}: {L[0]/max(L[1],1e-4):.1f}')
print('\ntime dependence: T_D in 8 bins, collected length and one gas parameter free')
for gA,gC in ((28.0,28.6),(28.0,28.0),(28.7,29.4)):
    wA=np.array([wat(gA/t*1e3,7000/gA) for t in TT['A']]); wC=np.array([wat(gC/t*1e3,7000/gC) for t in TT['C']]); print('gA,gC',gA,gC,'wA',wA.round(3),'wC',wC.round(3))
    for h in ('foil','loss'):
        for lab,m in (('w_D=w_C+d',lambda q:wC+q),('w_D=a*w_C',lambda q:wC*(1+q)),('w_D=w_C+r(wC-wA)/2',lambda q:wC+q*(wC-wA)/2)):
            def f(q,gc=26.5):
                ge=gc if h=='foil' else 29.6; return (gc*1e3/np.array([G.v(7000/ge,x) for x in m(q[0])])-TT['D'])/np.hypot(np.hypot(eT['D'],eT['C']*.9),4)
            s=least_squares(f,[.0]); e=1/np.sqrt((s.jac**2).sum()); print(f'   {h} {lab}: {s.x[0]:+.3f}+-{e:.3f} chi2 {2*s.cost:.1f}/7  T slope residual first-last {s.fun[0]-s.fun[-1]:+.1f}')
