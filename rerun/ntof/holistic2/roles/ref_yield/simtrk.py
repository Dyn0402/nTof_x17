"""simtrk.py -- Geant4 12B tracks (geant's b12test: 6e6 decays, truth beam offset (10,4.5); tables/caps: 2e6, truth (6,0)) of triggered arms as chamber-frame lines at the strips. -> cache/sim_{q10,q6}.parquet"""
import glob,numpy as np,pandas as pd
G='/media/ucla/work/ntof_pass2/holistic2/geant/'; WM=35.1; o=[]
def one(stem,k):
    t=pd.read_parquet(stem[0],columns=['event','arm','op','ov','full','u','v','w','tu','tv','ox','oy','oz','ke','own_p']); a=pd.read_parquet(stem[1],columns=['event','arm','wall_max','plas_max','pL','pR','g0','g1','g2','g3'])
    t=t[t.full&(t.op=='Radioactivation')&(t.ov=='He3Cap_CFRP')].merge(a,on=['event','arm']); t['um']=t.u+t.tu*(WM-t.w); t['vm']=t.v+t.tv*(WM-t.w); t['file']=k
    return t.drop(columns=['op','ov','full','u','v','w'])
import os; os.makedirs('cache',exist_ok=True)
q=pd.concat([one([f,f.replace('tracks','arms')],i) for i,f in enumerate(sorted(glob.glob(G+'sim/b12test/kt_00?_tracks.parquet')))],ignore_index=True); q.to_parquet('cache/sim_q10.parquet'); print('q10',len(q),q.groupby('arm').size().to_dict())
q=one([G+'tables/tracks_caps.parquet',G+'tables/arms_caps.parquet'],0); q.to_parquet('cache/sim_q6.parquet'); print('q6',len(q),q.groupby('arm').size().to_dict())
for n in('q10','q6'):
    d=pd.read_parquet(f'cache/sim_{n}.parquet'); s=d[(d.wall_max>=.285)&(d.plas_max>=3.2)]; print(n,'triggered per arm',s.groupby('arm').size().to_dict(),'births',d[['ox','oy','oz']].mean().round(2).tolist(),'rms',d[['ox','oy','oz']].std().round(2).tolist())
