"""carry.py -- share of the missing hard pulses (3-7 MeV, 8 bars, per 7e12 p; tube law) that each effect of this folder can carry. -> carry.csv"""
import pandas as pd; M={'none':(86,125),'B4C':(183,223),'3He':(651,692)}; G={'none':194,'B4C':224,'3He':578}; O=[]
for i,p in enumerate(M):
    for e,v,s in(('ENSDF spectra, xs weights (already inside the missing numbers)',(12.6,13.7,34.3)[i],(3,3,11)[i]),('tails that the weights cannot create (new)',(5,7,19)[i],(2,2,6)[i]),('capture cross sections, 0 +- 2 %',0,.02*G[p]),('two photons of one capture in one bar, < 1 %',0,.01*G[p]),('Bragg edges in aluminium, 0 +- 2 %',0,.02*.4*G[p]),('capsule excess (ratio 1.5 +- .3 instead of 1; 3He only, aluminium of the capsule 36 pulses)',18 if p=='3He' else 0,11 if p=='3He' else 0)): O.append(dict(effect=e,per=p,pulses=v,err=s,share_lead=100*v/M[p][0],share_nolead=100*v/M[p][1],err_lead=100*s/M[p][0]))
O=pd.DataFrame(O); O.to_csv('carry.csv',index=False); print(O.round(1).to_string())
