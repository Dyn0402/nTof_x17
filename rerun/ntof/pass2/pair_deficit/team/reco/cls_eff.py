"""cls_eff.py -- eps2 of triggered pairs by origin class, final data cuts; bootstrap error of the direct prediction."""
import numpy as np,pandas as pd,os
O='/media/ucla/work/ntof_pass2/pair5/team/reco/out/'; G='/media/ucla/work/ntof_pass2/g4_sim/same_arm/out/'
P=pd.read_parquet(G+'g4_pairs.parquet'); P=P[P.trig&(P[['tu1','tv1','tu2','tv2']].abs()<.5).all(axis=1)]
s=lambda k,n:f'{k/n:.3f}+-{np.sqrt(k/n*(1-k/n)/n):.3f} (n={n})'
for a,n1,data,de in (('A',10674,.0044172,.000179),('C',11380,.0040573,.000191)):
    q=pd.read_parquet(O+f'steps_pairs_{a}.parquet'); q=q[q.trig]
    c=P[P.arm==a].groupby(['file','event']).cls.first().rename('cls'); q=q.join(c,on=['file','eventID'])
    for k,g in q.groupby('cls'): print(a,f'{k:28s} P(>=1)',s((g.n4>=1).sum(),len(g)),' P(>=2)',s((g.n4>=2).sum(),len(g)),' matched',s((g.m4>=2).sum(),len(g)))
    f=O+f'steps_singles_{a}.parquet'
    if not os.path.exists(f): continue
    z=pd.read_parquet(f); e1=(z.n4>=1).mean(); f12=((z.n4>=2)).mean(); N=len(z); n2=len(q); p2=(q.n4>=2).mean(); m2=(q.m4>=2).mean(); p21=(q.n4>=1).mean()
    # k=0 events (triggered, long lepton, none in entry acceptance): from the 30k digi, direct.py
    k0,n10,n20={'A':(3659,215/1064,0),'C':(3652,97/1112,0)}[a]
    den=n1*e1+n2*p21+k0*n10
    num=n2*m2; rng=np.random.default_rng(1)
    b=[]; 
    for _ in range(2000):
        b.append(rng.binomial(n2,m2)*np.sqrt(1+0)/ (n1*rng.binomial(N,e1)/N+n2*p21+k0*n10)*rng.poisson(n2)/n2)
    print(f'{a}: eps1 (triggered, data cuts) {s((z.n4>=1).sum(),N)}; raw >=2 for one lepton {f12:.3f}; denominators {den:.0f}')
    print(f'   old formula {.0381 if a=="A" else .0365:.4f}*eps2/eps1 with new eps: P(>=2) {n2*p2/den*100:.2f} %, matched {num/den*100:.2f} +- {np.std(b)*100:.2f} %; brief {2.244 if a=="A" else 1.911} %;  factor on data/G4 {(.02244 if a=="A" else .01911)/(num/den):.2f} -> data/G4 {data/(num/den):.3f} +- {data/(num/den)*np.hypot(np.std(b)/(num/den),de/data):.3f}')
