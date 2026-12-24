"""Geant4 counterpart of trk_given_wall.py: P(>=1 accepted lepton in the gap | wall topology), same edges"""
import pandas as pd,numpy as np
rng=np.random.default_rng(2); MS,MP=.4751,3.3494
A=pd.read_parquet('../trigger/g4_arms.parquet'); print(A.columns.tolist(),len(A),A.fn.nunique())
L=pd.read_parquet('../trigger/lep20.parquet',columns=['fn','event','arm','tu','tv']); L['ok']=(L.tu.abs()<.5)&(L.tv.abs()<.5)
n=L.groupby(['fn','event','arm']).ok.agg(['sum','size']).reset_index(); A=A.merge(n,on=['fn','event','arm'],how='left').fillna({'sum':0,'size':0})
G=A[[f'g{i}' for i in range(4)]].to_numpy(float); G=np.clip(G+rng.normal(size=G.shape)*.16*np.sqrt(G*MS),0,None)
P=np.maximum(*[np.clip(A[c]+rng.normal(size=len(A))*.19*np.sqrt(A[c]*MP),0,None) for c in('pL','pR')])
b=G>=.29; far=(b[:,0]&b[:,2])|(b[:,1]&b[:,3])|(b[:,0]&b[:,3]); ng=b.sum(1); mx=G.max(1); f=(mx>=.29)&(P>=3.0)
for l,m in(('1 group',ng==1),('adjacent',(ng==2)&~far),('far',far),('1 group >1.5 MIP',(ng==1)&(mx>.72)),('1 group <1.5',(ng==1)&(mx<=.72)),('all',ng>0)):
    q=A[f&m]; N=len(q); e=lambda k:f'{k/N:.3f}+-{max(k,1)**.5/N:.3f}'
    print(f'{l:18s} n {N:6d} share {100*N/f.sum():6.2f} % P(>=1 acc lepton) {e((q["sum"]>=1).sum())} any-angle {e((q["size"]>=1).sum())} P(>=2) {e((q["sum"]>=2).sum())}')
