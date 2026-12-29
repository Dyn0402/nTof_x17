"""edge_split.py -- early plastic pulses made by the field outside the beam (room's edge source, runs rn_*), split by the energy of the particle that starts at the floor, and by time. Per 7e12 p, 8 bars, room's smearing and capture weights. Scaled .98-.99 for the missing rear sheet (table.py). -> edge_split.csv"""
import os,sys; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic3/room'); import numpy as np,pandas as pd
import base; from base import P,smear,ana
W=os.path.dirname(os.path.abspath(__file__))+'/'
Wt=pd.read_csv('../xs/cap/reweight_capture.csv').pivot(index='Z',columns='Edep_lo',values='weight').ffill(axis=1).clip(.1,8).fillna(1.); LU=np.ones((120,24))
for z in Wt.index: LU[z]=Wt.loc[z].to_numpy()
rng=np.random.default_rng(3); R=[]; TB=[1.0079,4,7,19.95]; EB=[0,1e5,1e7,1e8,1e12]; EN=['<0.1','0.1-10','10-100','>100']
for s,pre in {'none lead':'rn_no_ins','none nolead':'rn_no_nopb','3He lead':'rn_he_ins'}.items():
    J={t:j for t,j in ana.jobs(['condor/mains2.sub']).items() if t.startswith(pre) and os.path.exists(f'eos/mains2/{t}_clu.root')}; N=sum(j['n'] for j in J.values()); j=next(iter(J.values())); w0=ana.halo_n(j['opt'],j['lo'],j['hi'])/N; C=np.zeros((2,4,3)); V=np.zeros((2,4,3)); H=np.zeros((2,4))
    for t in J:
        a=ana.uproot.open(f'eos/mains2/{t}_clu.root')['clu'].arrays(['p','arm','t','kind','Z','E0'],library='np'); k=a['kind']!=3; tm=a['t']/1e6
        for arm,A in enumerate('DBAC'):
            for i in(0,1):
                q=k&(a['arm']==arm)&(a['p'][:,i]>.3)&(tm>TB[0])&(tm<TB[-1]); p=a['p'][q,i].astype(float); b=f'{A}{i+1}'; w=w0*np.where(a['kind'][q]==1,LU[a['Z'][q],np.minimum((p*2).astype(int),23)],1.)
                for rep in range(8):
                    e=smear(p,rng.normal(size=len(p)),P.a[b],P.b[b])
                    for c,(lo,hi) in enumerate(((1,1.75),(3,7))):
                        m=(e>lo)&(e<hi); ie=np.digitize(a['E0'][q][m],EB)-1; it=np.digitize(tm[q][m],TB)-1; np.add.at(C[c],(ie,it),w[m]/8); np.add.at(V[c],(ie,it),w[m]**2/8)
    for c,n in enumerate(('soft','hard')):
        f=(.99,.98)[c]
        for ie in range(4):
            for it in range(3): R.append(dict(set=s,win=n,E_MeV=EN[ie],t=f'{TB[it]:.0f}-{TB[it+1]:.0f}',n=C[c,ie,it]*f,e=V[c,ie,it]**.5*f))
R=pd.DataFrame(R); R.to_csv(W+'edge_split.csv',index=False); print(R.pivot_table(index=['set','win','E_MeV'],columns='t',values='n',sort=False).assign(total=lambda d:d.sum(axis=1)).round(1).to_string()); print(R.groupby(['set','win'],sort=False).agg(n=('n','sum'),e=('e',lambda x:(x**2).sum()**.5)).round(1))
