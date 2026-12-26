"""share.py -- what the old numbers of the model that stay fixed would do at the new place: share of own triggers with a track (12B, geant prod), at (6,0) and (10.9,7.0); and the neighbour pairs one by one instead of the mean of eight. -> prints"""
import glob,sys,numpy as np,pandas as pd,os; G='/media/ucla/work/ntof_pass2/holistic2/geant/'; sys.path[:0]=[G+'b12']; import beamweight as BW
ED={2:2.99,1:2.03,3:2.25,0:2.46}; F=sorted(glob.glob(G+'sim/prod/*_arms.parquet')); q=pd.read_parquet('cache/simnew_b12.parquet',columns=['file','event','arm']); q['k']=1; P=lambda e,p:BW.P(e.x-BW.CAP[0]-p[0],e.z-BW.CAP[1]-p[1]); S={}
for i in range(len(F)):
    a=pd.read_parquet(F[i],columns=['event','arm','plas_max','wall_max']); a=a[(a.plas_max>a.arm.map(ED))&(a.wall_max>.31)].merge(pd.read_parquet(F[i][:-13]+'_events.parquet',columns=['event','x','z']),on='event').merge(q[q.file==i],on=['event','arm'],how='left')
    a['t']=a.k.notna(); m=.796*P(a,(10.,4.5))+.204*P(a,(6.,0.))
    for p in((6.,0.),(10.9,7.)):
        w=np.where(m>0,P(a,p)/np.where(m>0,m,1),0)
        for r in range(4): z=(a.arm==r).to_numpy(); s=S.setdefault((p,r),[0,0]); s[0]+=w[z&a.t.to_numpy()].sum(); s[1]+=w[z].sum()
for (p,r),s in S.items(): print(p,'DBAC'[r],'own triggers per 1e6 decays %.0f'%(s[1]/39.2),'share with a track %.4f'%(s[0]/s[1]))
