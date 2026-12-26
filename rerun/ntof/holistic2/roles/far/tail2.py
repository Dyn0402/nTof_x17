"""tail2.py -- tail of capsule tracks beyond 40/60/100 mm: (i) Geant4+digitised+muon resolution (tail.csv), (ii) the same with scatter widened to the measured core, (iii) data-driven: source (7 mm) + measured crosser kink scaled to the measured core width.  Mean and half spread of (ii),(iii) are used. -> tail2.csv"""
import numpy as np,pandas as pd; from kinksim import smear; 
g=np.random.default_rng(1); rob=lambda x:(np.quantile(x,.84)-np.quantile(x,.16))/2
Z=pd.read_parquet('cache/sim_b12_moved.parquet'); J=pd.read_parquet('cache/cross.parquet'); J=J[J.cross&(J.sl.abs()>40)]; C4=pd.read_csv('core4.csv'); O=[]; core=pd.read_csv('core.csv')
for a in 'ACD':
    z=Z[(Z.a=='ABCD'.index(a))&(Z.ty.abs()<.5)&(Z['tx'].abs()<.5)]; sg=core[(core.arm==a)&(core['sample']=='all')].sigma_mm.iloc[0]; tgt=np.hypot(rob(z.s),sg); s1=z.s.to_numpy()+240*smear(a,len(z))
    # (ii) scale the deviation from the source: s = src + scat; approximate by scaling all about 0 beyond the source width
    src=7.2; sc=np.sqrt((tgt**2-src**2)/(rob(s1)**2-src**2)); 
    s2=s1*sc
    e='C' if a=='C' else 'A'; k=J[(J['T']>.6 if e=='A' else J['T']<-.6)&J['own'+e]]['k'+e].to_numpy(); lam=np.sqrt(tgt**2-src**2)/(240*rob(k)); s3=g.normal(size=400000)*src+240*lam*g.choice(k,400000)
    for n,s in (('i',s1),('ii',s2),('iii',s3)): O.append(dict(arm=a,m=n,s68=rob(s),lam=lam,**{f'f{x}':(abs(s)>x).mean() for x in(40,60,100,160)}))
O=pd.DataFrame(O); print(O.round(4).to_string()); O.to_csv('tail2.csv',index=False)
