"""cache40.py -- 40-74 ms emulated wall x plastic candidates of scint/cand2 (36 sub-runs, full trees) and the beam-off cosmics, one slim table -> cache40.parquet, cos.parquet, expo.json"""
import pandas as pd,numpy as np,glob,json,os
H='/media/ucla/work/ntof_pass2/holistic/scint/'; D=[];nb=0;PR=0
for f in sorted(glob.glob(H+'cand2/*.parquet')):
    c=pd.read_parquet(f,columns=['s0','s1','s2','s3','p1','p2','arm','t','bunch','run','ppp']); nb+=int(c.bunch.nunique()); PR+=float(c.groupby("bunch").ppp.first().sum())*1e10; c=c[(c.t>40)&(c.t<74)]; D.append(c[(c[['s0','s1','s2','s3']].max(axis=1)>20)&(c[['p1','p2']].max(axis=1)>90)])
D=pd.concat(D,ignore_index=True).drop(columns='ppp'); D.to_parquet('cache40.parquet')
C=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(H+'cosmics_*.parquet'))]); n=int(C.groupby('ntof').nb.first().sum()); C=C[(C[['s0','s1','s2','s3']].max(axis=1)>20)&(C[['p1','p2']].max(axis=1)>90)][['arm','s0','s1','s2','s3','p1','p2']]; C.to_parquet('cos.parquet')
json.dump(dict(bunches=nb,protons=PR,Q=PR/7e12,cos_live_ms=n*78.1),open('expo.json','w')); print(nb,PR/7e12,len(D),len(C),n)
