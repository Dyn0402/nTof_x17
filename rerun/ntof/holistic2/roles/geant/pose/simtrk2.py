"""simtrk2.py -- as ref_yield/simtrk.py for b12prod (k: beam (10,4.5); f: beam (6,0), same capsule) and b12test -> cache/sim_p10.parquet, cache/sim_p6.parquet; column file = running number (p10: 0-5 b12test, 6-29 k_000-k_023)"""
import glob,numpy as np,pandas as pd; P='/media/ucla/work/ntof_pass2/holistic2/geant/sim/prod/'; WM=35.1
def one(f,k):
    t=pd.read_parquet(f,columns=['event','arm','op','ov','full','u','v','w','tu','tv','ox','oy','oz','ke']); a=pd.read_parquet(f.replace('tracks','arms'),columns=['event','arm','wall_max','plas_max','pL','pR']); a=a[(a.wall_max>=.285)&(a.plas_max>=3.2)]
    t=t[t.full&(t.op=='Radioactivation')&(t.ov=='He3Cap_CFRP')&(t.tu.abs()<.6)&(t.tv.abs()<.6)].merge(a,on=['event','arm']); t['um']=t.u+t.tu*(WM-t.w); t['vm']=t.v+t.tv*(WM-t.w); t['file']=k; return t.drop(columns=['op','ov','full','u','v','w','event'])
for n,g in (('p10',sorted(glob.glob(P+'tkt_*_tracks.parquet'))+sorted(glob.glob(P+'k_*_tracks.parquet'))),('p6',sorted(glob.glob(P+'f_*_tracks.parquet')))): q=pd.concat([one(f,i) for i,f in enumerate(g)],ignore_index=True); q.to_parquet(f'cache/sim_{n}.parquet'); print(n,len(g),len(q),q.groupby('arm').size().to_dict())
