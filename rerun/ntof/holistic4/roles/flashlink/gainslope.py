"""gainslope.py: relative gain of A in run_161 by matching quantiles only where the cluster charge is well above threshold and below saturation; chain of neighbouring voltages; C (fixed voltage) is the control. Compare with the flash charge."""
import numpy as np,pandas as pd,uproot,glob,os
from gainv import load,clusters,FEU,W
S={}
for f in sorted(glob.glob(W+'hits/*.root')):
    v=int(os.path.basename(f)[:3]); e=load(f); nt=len(np.unique(e['eventId']))
    for a in FEU:
        for i,feu in enumerate(FEU[a]):
            d,_=clusters(e,feu); d=d[(d.n>=3)&(d.n<=40)]; S[v,a,'xy'[i]]=(nt,np.sort(d.q.to_numpy())[::-1])
V=sorted({k[0] for k in S}); r=np.geomspace(.002,.2,60); lo,hi=6000,40000
def Q(k): nt,q=S[k]; i=(r*nt).astype(int); return np.where(i<len(q),q[np.minimum(i,len(q)-1)],0.)
fl=pd.read_csv('/home/dylan/PycharmProjects/nTof_x17/ntof_gamma_flash/charge_configs/results/flash_charge_all_subruns.csv'); fl=fl[(fl.run=='run_161')&fl.subrun.str.contains('dA700')]; fl['V']=fl.subrun.str.extract(r'rA(\d+)')[0].astype(int); fl=fl.pivot(index='V',columns='det',values='q_per_1e12p_nc')
import json; G=json.load(open('/home/dylan/PycharmProjects/nTof_x17/garfield_sim/results/Ar_iC4H10_90_10_CERN_450m.json')); gar=np.interp(V,G['voltages'],np.log(G['gain_mean']))
R=pd.DataFrame(index=V)
for a in 'AC':
    for vw in 'xy':
        c=[0.]
        for v0,v1 in zip(V[:-1],V[1:]):
            q0,q1=Q((v0,a,vw)),Q((v1,a,vw)); m=(q0>lo)&(q1>lo)&(q0<hi)&(q1<hi); c.append(c[-1]+(np.median(np.log(q1[m]/q0[m])) if m.sum()>3 else np.nan))
        R[f'ln {a}{vw}']=c
R['ln flash A']=np.log(fl.A/fl.A.iloc[0]); R['ln flash C']=np.log(fl.C/fl.C.iloc[0]); R['ln Garfield']=gar-gar[0]
R=R-R.loc[540]; print(R.round(3)); R.to_csv(W+'gainslope.csv')
g=(R['ln Ax']+R['ln Ay'])/2; v=np.array(V,float); m=(v>=510)&(v<=570)
for n,y in(('tracks A',g),('tracks A minus C',g-(R['ln Cx']+R['ln Cy'])/2),('flash A',R['ln flash A']),('flash A minus C',R['ln flash A']-R['ln flash C']),('Garfield',R['ln Garfield'])):
    p=np.polyfit(v[m],y[m],1); p1=np.polyfit(v[v<=540],y[v<=540],1); print(f'{n:18s} e-fold 510-570: {1/p[0]:.1f} V; 500-540: {1/p1[0]:.1f} V')
