"""hall.py -- triggers per 7.63 MeV gamma that enters the simulated box (role calo's gtb/gsd samples) at scint's edges, and an order-of-magnitude hall expectation"""
import absg4 as A
for t in('gtb','gsd','spl'):
    q,ns=A.run(t); print(t,'gammas/decays',ns,'triggers per one: %.5f +- %.5f'%(len(q)/ns,len(q)**.5/ns),'per arm',q.arm.map(A.AR).value_counts().sort_index().to_dict(),'no track in gas %.2f'%(q.ntrk==0).mean())
