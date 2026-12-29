"""alow.py -- range of the factor D on direct aluminium captures (1-20 ms, near the set-up) allowed by the 28Al number."""
import numpy as np,pandas as pd
T=pd.read_csv('share.csv',index_col=0); near=['chamber','frame','plastic','target','wall','liquid']; B='b 1-20 dir'; W=T.loc['ALL','c 1-20 wand']+T.loc['ALL','e >20 wand']; W=W; e=T.loc['ALL','a <1 ms']; Dn=T.loc[near,B].sum()+T.loc[near,'d >20 dir'].sum(); Dh=T.loc[['floor','hall'],B].sum(); print('near direct %.0f, hall+floor direct %.0f, wandered %.0f, <1 ms %.0f'%(Dn,Dh,W,e))
for lab,(P,Pw) in {'Geant4':(1,1),'W .6':(1,.6),'W .6 and P 1.3':(1.3,.6),'W .26 (fit Fe)':(1,.26),'fit Fe: P 1.28, W .26, H 2.5 on direct and wandered':(1.28*2.5,.26*2.5)}.items(): print(lab,'expected 28Al',round(P*(Dn+Dh)+Pw*W+e),'ratio to 627 %.2f'%((P*(Dn+Dh)+Pw*W+e)/627))
r=np.random.default_rng(1); N=400000; g=lambda m,s:np.maximum(r.normal(m,s,N),0)
for lab,m,ee,es,hs in (('central: data 365+-24, eff 15 %, W .6+-.2, <1 ms 1+-.3, hall 1+-.3',365,.15,.3,.3),('wide: <1 ms and hall 0-1.5 flat',365,.15,None,None)):
    eff=r.normal(1,ee,N).clip(.4); w=g(.6,.2); a=g(1,es) if es else r.uniform(0,1.5,N); h=g(1,hs) if hs else r.uniform(0,1.5,N); D=(r.normal(m,24,N)/eff-w*W-a*e-h*Dh)/Dn; k=D>0; print(lab,'| D near direct: unconstrained median %.2f, 16-84 %.2f..%.2f, 97.5 %% %.2f, 99.9 %% %.2f; with D>0: median %.2f, 95 %% upper %.2f'%(np.median(D),*np.percentile(D,[16,84,97.5,99.9]),np.median(D[k]),np.percentile(D[k],95)))
print('absolute upper: nothing else makes 28Al: D = %.2f (eff 1), %.2f (eff .85), %.2f (eff .7)'%(365/Dn,365/.85/Dn,365/.7/Dn))
