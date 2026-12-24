"""Data: fraction of tracked events (own trigger) with >=2 tracks vs plastic energy (muon-calibrated MeV), >=25 ms; accidental rate b*rho removed bin by bin with the same a+b*rho fit."""
import pandas as pd,numpy as np,json
c=json.load(open('/media/dylan/data/x17/calorimetry/c1/calib_plastic_e.json'))['bars']; an=json.load(open('/media/dylan/data/x17/calorimetry/wp/summary.json'))['anchor_plas']
K={k:c[k]['mip_mpv_mv']/an[k] for k in c}; print(K)
D=pd.read_parquet('data_late_tracks.parquet',columns=['run','subrun','event_id','arm','t_since_flash_ns','wall','p1_amp_on','p2_amp_on','hw_A','hw_C','hw_D'])
D=D[D.arm.isin(list('ACD'))]
for b in (1,2): D[f'e{b}']=D[f'p{b}_amp_on'].fillna(0)/D.arm.map({a:K[f'PSS{a}{b}'] for a in 'ACD'})
E=D.groupby(['run','subrun','event_id','arm']).agg(n=('arm','size'),t=('t_since_flash_ns','first'),e1=('e1','first'),e2=('e2','first'),wall=('wall','first'),A=('hw_A','first'),C=('hw_C','first'),D=('hw_D','first')).reset_index(); E['e']=E[['e1','e2']].max(axis=1)
E['own']=np.where(E.arm=='A',E.A,np.where(E.arm=='C',E.C,E.D)); E.to_parquet('data_late_ev_E.parquet')
B=[0,1.5,2,2.5,3,3.5,4,4.5,5,6,8,60]
for a in 'ACD':
    q=E[(E.arm==a)&E.own]; print(a,'quantiles e',q.e.quantile([.005,.1,.25,.5,.75,.9]).round(2).tolist())
    for lo,hi in zip(B[:-1],B[1:]):
        x=q[(q.e>=lo)&(q.e<hi)]; k=(x.n>=2).sum()
        if len(x)>500: print(f'  {lo}-{hi} MeV N={len(x)} f={k/len(x)*100:.3f}+-{np.sqrt(k)/len(x)*100:.3f}%')
