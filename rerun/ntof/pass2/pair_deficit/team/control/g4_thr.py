"""r2 and cross pairs with the MEASURED muon-calibrated edges per bar class, smeared; wall-only second-arm coincidences"""
import pandas as pd, numpy as np
rng=np.random.default_rng(1); W0,P0=.4751,3.3494
g=pd.read_parquet('g4_tracklike.parquet',columns=['file','event','armL','track','tu','tv','trig_arms','wall_eV','plas_eV']); g['acc']=(g.tu.abs()<.5)&(g.tv.abs()<.5); g['k']=pd.factorize(g.file.astype(str)+'_'+g.event.astype(str))[0]
rows=[]
for lab,tp in dict(A=(2.88,2.59),C=(2.11,2.20),D=(2.84,2.23)).items():
    T=[]
    for rep in range(10):
        e=g.plas_eV/1e6; es=e+rng.normal(size=len(g))*.2*np.sqrt(e.clip(0)*P0); w=g.wall_eV/1e6; ws=w+rng.normal(size=len(g))*.16*np.sqrt(w.clip(0)*W0)
        th=np.where(rng.random(len(g))<.5,*tp)
        f=(es>=th)&(ws>=.28)                       # 26 mV/92.8, 38/129.6 -> 0.28-0.29 MeV
        kk=set(zip(g.k[f],g.armL[f])); s=g[g.acc]; ok=[(a,b) in kk for a,b in zip(s.k,s.armL)]; s=s[ok]
        n=s.groupby(['k','armL']).size(); s2=g[g.acc&g.k.isin(s.k)]; m=s2.groupby('k').armL.nunique()
        wo=g[(ws>=.28)&g.k.isin(s.k)].groupby('k').armL.nunique()
        T.append(((n>=2).mean(),(m>=2).mean(),len(n),(n>=2).sum(),(wo>=2).sum()/len(n)))
    T=np.array(T).mean(0); rows.append(dict(edge_of=lab,r2=100*T[0],r2_err=100*T[0]/T[3]**.5,cross_per_event=100*T[1],n=T[2],wall_2arms=100*T[4]))
print(pd.DataFrame(rows).round(3).to_string())
