"""cascade.py: r2 of capsule-Al captures in the Geant4 library, corrected from Geant4's line yields to evaluated ones.  Needs the local hard-line run (tracks per 7.72 MeV gamma)."""
import numpy as np,pandas as pd
from load import leptons
from quote import load,one
n,LH,CH=load('hard_'); t,k,d,x,cl=one(LH,CH,.2375,1.675); Th=k/n; eTh=np.sqrt(k)/n; print(f'local run: {n} gammas, tracked triggered arms per 7.72 gamma {Th:.5f}+-{eTh:.5f}, pairs {d} ({cl}) r2_hard {100*d/k:.2f}+-{100*d**.5/k:.2f} %')
NC=14159091; L=leptons(); b=(L.span>=20)&(L.tu.abs()<.5)&(L.tv.abs()<.5)&(L.cap=='ncapture_wall_al')&(L.trig_arms>0); B=L[b]; T=B.groupby(['arm','eid']).ngroups/NC
P=pd.read_parquet('pairs_trig_all4.parquet'); P=P[P.cap=='ncapture_wall_al']; hard=(P.cls=='e+e-')&(P.gE>7.6); soft=(P.cls=='e+e-')&~(P.gE>7.6); dl=P.cls.isin(['delta','eIoni other']); tw=P.cls.isin(['two gammas/other','two e- one gamma'])
q=np.exp(-2.035)*(3.035); s=1-np.exp(-2.035); hG=q+.30*s+.05*s; To=T-hG*Th; print('Geant4 yields: 7.725/7.726 ->',q+.3*s,'hard total',hG,' tracks per capture',T,'from hard',hG*Th/T)
Ph=hard.sum()/NC/hG; Po=soft.sum()/NC; print(f'library pairs per hard gamma {Ph:.3e} -> r2_hard(e+e-) {100*Ph/Th:.2f} %')
r0=len(P)/NC/T
for lab,h in (('geant4',hG),('iaea',.0574/.231),('older 26.8 %',.268+.044)):
    f=1. if lab=='geant4' else 1/s; T1=h*Th+To*f; ee=h*Ph+Po*f; de=dl.sum()/NC*T1/T
    for w in ((1.,) if lab=='geant4' else (0.,1.)):
        p=ee+de+w*tw.sum()/NC; print(f'{lab:14s} two-gamma pairs x{w:.0f}: tracks/capture x{T1/T:.2f}, r2 {100*p/T1:.2f} %  -> x{p/T1/r0:.3f}   (Th +-1 sigma: ',end='')
        v=[]
        for z in (-1,1): Tz=Th+z*eTh; Tt=h*Tz+(T-hG*Tz)*f; v.append((ee+dl.sum()/NC*Tt/T+w*tw.sum()/NC)/Tt/r0)
        print(np.round(v,3),')')
