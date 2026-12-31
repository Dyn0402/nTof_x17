"""m2: own count of hard, soft and 28Al pulses in Geant4 (old and new), without room10's obs(); one smear draw set; raw and corrected"""
import numpy as np,pandas as pd,sys
from ntof_calorimetry import scint_cal as sc
C='/media/ucla/work/ntof_pass2/holistic10/room10/cache/'; W=pd.read_csv('/media/ucla/work/ntof_pass2/holistic3/xs/cap/reweight_capture.csv'); lut={(int(z),float(e)):w for z,e,w in zip(W.Z,W.Edep_lo,W.weight)}; EL=np.sort(W.Edep_lo.unique()); print('reweight table edges',EL,'Z',sorted(W.Z.unique()))
LU=np.ones((120,len(EL)))
for z in W.Z.unique():
    last=1.
    for i,e in enumerate(EL):
        v=lut.get((int(z),float(e)),np.nan); last=v if v==v else last; LU[int(z),i]=np.clip(last,.1,8)
r=np.random.default_rng(77); PER=dict(none='none',B4C='pre',**{'3He':'pre'}); G='DBAC'; NR=6
def cnt(f,per):
    x=np.load(C+f); p,g,arm,k,Z,A,w=[x[q] for q in('p','g','arm','kind','Z','A','w')]; t=x['t']/1e6; t=t+72.2985e-3*19.5/np.sqrt(x['E0'])*(19.66/19.5-1); win=(t>1.008)&(t<20)&(k!=3); al=(k==3)&(A==28)&((Z==13)|(Z==14)); o={}; 
    def add(n,ww): a=o.setdefault(n,[0.,0.]); a[0]+=ww.sum()/NR; a[1]+=(ww**2).sum()/NR
    for a in range(4):
        for b in(0,1):
            n=G[a]+str(b+1); m=(arm==a)&(p[:,b]>1e-3); 
            for sel,lab,pp in((win,'prompt',per),(al,'al','prod')):
                q=np.flatnonzero(m&sel); e=p[q,b].astype(float)
                for _ in range(NR):
                    E=sc.plastic_MeV(sc.smear_mV(e,n,r,period=pp),n,period=pp)[0]
                    if lab=='al': add('Al28 bars',w[q][(E>=1)&(E<3)]); continue
                    i=np.clip(np.digitize(e,EL)-1,0,len(EL)-1); wl=w[q]*np.where(k[q]==1,LU[Z[q],i],1.); h=(E>3)&(E<7); add('hard',wl[h]); add('hard noLU',w[q][h]); add('hard Al',wl[h&(Z[q]==13)]); add('soft',wl[(E>1)&(E<1.75)])
        for i in range(4):
            q=np.flatnonzero((arm==a)&(g[:,i]>1e-3)&al); n=G[a]+str(i+1)
            for _ in range(NR): E=sc.smear_wall_mV(g[q,i].astype(float),n,r)/sc.W.k[n]; add('Al28 walls',w[q][(E>=.5)&(E<1.2)])
    return {n:(v[0],v[1]**.5) for n,v in o.items()}
D={'none':273.68,'B4C':399.86,'3He':1210.74}
for lab,F in(('new',dict(none='new_none_171.npz',B4C='new_B4C_224.npz',**{'3He':'new_3He_141.npz'},E_none='new_E_none_42.npz',E_3He='new_E_3He_24.npz',E_nopb='new_E_nopb_28.npz')),('old',dict(none='old_none_368.npz',**{'3He':'old_3He_219.npz'},E_none='old_E_none_40.npz',E_3He='old_E_3He_30.npz'))):
    R={s:cnt(f,PER['3He' if '3He' in s else 'B4C' if s=='B4C' else 'none']) for s,f in F.items()}
    for s in R: print(lab,s,{n:f'{v:.1f}+-{e:.1f}' for n,(v,e) in R[s].items()})
    for s in D:
        if s in R: e='E_3He' if s=='3He' else 'E_none'; h=R[s]['hard'][0]+R[e]['hard'][0]; er=np.hypot(R[s]['hard'][1],R[e]['hard'][1]); print('   ',lab,s,'hard target+edge %.1f +- %.1f'%(h,er),'data/G4 %.3f'%(D[s]/h),'without LU %.3f'%(D[s]/(R[s]['hard noLU'][0]+R[e]['hard noLU'][0])))
    x=R['3He']; k=.96*.86 if lab=='old' else 1; print('   28Al bars %.1f walls %.1f after factor %.4f (page 505, 598)'%(x['Al28 bars'][0]*k,x['Al28 walls'][0]*k,k))
