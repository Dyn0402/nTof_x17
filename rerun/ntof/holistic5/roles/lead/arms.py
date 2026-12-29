"""arms.py -- Geant4: what 96 kg of lead in the lower pipe adds to plastic pulses > 2.4 MeV with a wall pulse and to hard pulses, by arm and time, with 3He or none in the beam (beam-edge part, lead - no lead), against the data rate with 3He"""
import sys,os,numpy as np,pandas as pd; H='/media/ucla/work/ntof_pass2/holistic3/room/'; sys.path.insert(0,H); os.chdir(H); import ana
o={}
for s in('rn_no_ins','rn_no_nopb'):
    J={t:j for t,j in ana.jobs(['condor/mains2.sub']).items() if t.startswith(s) and os.path.exists(f'eos/mains2/{t}_clu.root')}; n=sum(j['n'] for j in J.values()); h=np.zeros((4,3,2)); 
    for t,j in J.items():
        d=ana.clu(f'eos/mains2/{t}_clu.root'); w=ana.halo_n(j['opt'],j['lo'],j['hi'])/n; d=d[(d.kind!=3)]
        for a in range(4):
            for i,(x,y) in enumerate(((1,4),(4,20),(1,20))): q=d[(d.arm==a)&(d.ms>=x)&(d.ms<y)]; h[a,i]+=[w*((q[['p0','p1']]>3)&(q[['p0','p1']]<7)).sum().sum(),w*q.trig.sum()]
    o[s]=h; W=w
D=o['rn_no_ins']-o['rn_no_nopb']
for a in range(4): print('arm','DBAC'[a],'hard added 1-4, 4-20 ms',D[a,:2,0].round(1),'triggers added 1-20 ms',round(D[a,2,1],1),'counts/weight',round(W,3))
print('sum hard',D[:,:,0].sum(0).round(1),'triggers',D[:,:,1].sum(0).round(1),'+-',((o['rn_no_ins']+o['rn_no_nopb'])[:,:,1].sum(0)*W)**.5)
