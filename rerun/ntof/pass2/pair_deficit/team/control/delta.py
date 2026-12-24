"""second-track fraction of a LONE electron born in the capsule (what a beta emitter gives), from G4 capsule Compton electrons, vs energy"""
import pandas as pd,numpy as np
g=pd.read_parquet('control/g4_tracklike.parquet',columns=['file','event','armL','track','parent','op','ov','ke0','tu','tv','trig_arms','px0','py0','pz0','w_min','w_max']); g['acc']=(g.tu.abs()<.5)&(g.tv.abs()<.5); g['k']=pd.factorize(g.file.astype(str)+'_'+g.event.astype(str))[0]
p=g[(g.op=='compt')&g.ov.isin(['He3Cap_Al','He3Cap_CFRP','He3Gas'])]
d=g[g.op=='eIoni']
for lab,P in (('triggered',p[p.trig_arms!=0]),('all',p)):
  P=P[P.acc]
  for lo,hi in ((0,20),(3,5),(5,6),(6,8)):
    q=P[(P.ke0>=lo)&(P.ke0<hi)]; m=q.merge(d[d.acc],left_on=['k','armL','track'],right_on=['k','armL','parent'],suffixes=('','_d')); mo=q.merge(d[d.acc],left_on=['k','track'],right_on=['k','parent'],suffixes=('','_d')); mo=mo[mo.armL!=mo.armL_d]
    adj=mo[[{a,b} not in ({'A','C'},{'B','D'}) for a,b in zip(mo.armL,mo.armL_d)]]
    c=(m.px0*m.px0_d+m.py0*m.py0_d+m.pz0*m.pz0_d).clip(-1,1); n=len(q); k=len(m)
    print(f'{lab:9s} KE {lo}-{hi}: n {n} own delta in same chamber {100*k/n:.3f}+-{100*k**.5/n:.3f} %, open med {np.degrees(np.arccos(c)).median():.1f} | per adjacent arm {100*len(adj)/2/n:.3f}+-{50*len(adj)**.5/n:.3f}')
