"""own reading of physics' Geant4 12B runs: second tracks (same / adjacent chamber), folded with reco's class efficiencies; run from team/physics"""
import numpy as np,pandas as pd
n=0;L=[];C=[]
for i,f in enumerate(('b12_21','b12_22')):
    n+=int(open(f'g4/{f}.n').read()); l=pd.read_parquet(f'g4/{f}_lep.parquet'); c=pd.read_parquet(f'g4/{f}_scint.parquet'); l['eventID']+=i*10**8; c['eventID']+=i*10**8; L.append(l); C.append(c)
L=pd.concat(L);C=pd.concat(C); print('decays',n)
rng=np.random.default_rng(5); C['ps']=C.plas+rng.normal(size=len(C))*.2*np.sqrt(C.plas*3.35)
E2={'A':{'conv':.375,'eIoni':.185,'other':.37},'C':{'conv':.388,'eIoni':.222,'other':.38}}; E1={'A':.843,'C':.806}; F12={'A':.05,'C':.02}
OPP={0:1,1:0,2:3,3:2}
for ch,ed in dict(A=(2.88,2.59),C=(2.11,2.20)).items():
    f=C[(C.wall>=.285)&(C.ps>=np.where(rng.random(len(C))<.5,*ed))]; key=set(zip(f.eventID,f.armID)); T=len(key)
    l=L[(L.tu.abs()<.5)&(L.tv.abs()<.5)&L.eventID.isin(f.eventID)]; ow=np.array([(e,a) in key for e,a in zip(l.eventID,l.armID)]); o=l[ow]
    g=o.groupby(['eventID','armID']); k=g.size(); cl=g.op.agg(lambda s:'conv' if (s=='conv').any() else 'eIoni' if (s=='eIoni').any() else 'other')[k>=2]; N=len(k); v=cl.value_counts().to_dict()
    y=sum(E2[ch][c]*m for c,m in v.items())/N/E1[ch]; ey=np.sqrt(sum(E2[ch][c]**2*m for c,m in v.items()))/N/E1[ch]
    # adjacent: own-fired arm with track, a track in each adjacent arm
    S=l.groupby('eventID').armID.agg(set); adj=sum(sum((b in S[e]) for b in range(4) if b!=a and b!=OPP[a]) for e,a in k.index)
    print(f'{ch} edges: arm triggers/decay {T/n:.4f}; track|trigger {N/T:.3f} x eps1 = {N/T*E1[ch]:.3f}; true second {100*(k>=2).sum()/N:.3f}+-{100*(k>=2).sum()**.5/N:.3f} % {v}; reconstructed {100*y:.3f}+-{100*ey:.3f} + fakes {F12[ch]} = {100*y+F12[ch]:.3f} %; per adjacent arm true {100*adj/2/N:.3f}+-{50*adj**.5/N:.3f} %')
print('--- separation-folded with REAL-on-REAL overlay efficiencies (reco/bench.py, P(both | each found alone))')
RE=np.array([.04,.49,.54,.78,.77]); RD=np.array([.0,.14,.46,.57,.57]); EE=[0,12,24,40,80,500]
for ch,ed in dict(A=(2.88,2.59),C=(2.11,2.20)).items():
    f=C[(C.wall>=.285)&(C.ps>=np.where(rng.random(len(C))<.5,*ed))]; key=set(zip(f.eventID,f.armID)); l=L[(L.tu.abs()<.5)&(L.tv.abs()<.5)]; l=l[[k in key for k in zip(l.eventID,l.armID)]]
    N=l.groupby(['eventID','armID']).ngroups; l=l.assign(um=l.u+l.tu*(35.1-l.w),vm=l.v+l.tv*(35.1-l.w)); d=l[l.groupby(['eventID','armID']).trackID.transform('size')>=2]
    r=[]; ke=[]
    for _,q in d.groupby(['eventID','armID']): a,b=q.iloc[0],q.iloc[1]; r.append(max(abs(a.um-b.um),abs(a.vm-b.vm))); ke.append(min(a.ke,b.ke))
    h=np.histogram(r,EE)[0]; e1=E1[ch]
    print(ch,'sep shares',(h/h.sum()).round(3),'softer KE q25/50/75',np.quantile(ke,[.25,.5,.75]).round(2),f'eps2 digitised-by-sep {(h*RD).sum()/h.sum():.3f} real-by-sep x eps1^2 {(h*RE).sum()/h.sum()*e1**2:.3f} -> pair fraction {100*(h*RD).sum()/N/e1:.3f} / {100*(h*RE).sum()/N*e1:.3f} % (+ fakes {F12[ch]})')
