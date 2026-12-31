"""fcut.py -- data only: close second tracks of A and C against the compactness f, after randoms and cosmics; energy proxy (q/median) of the less extended track"""
import pandas as pd,numpy as np
S='/media/ucla/work/ntof_pass2/holistic3/second/'; O=pd.read_csv(S+'norm.csv').set_index(['arm','half']); D=pd.read_parquet(S+'pairs_beam.parquet'); M=pd.read_parquet(S+'pairs_off.parquet'); P=pd.read_parquet(S+'sim_pairs.parquet'); Q=pd.read_parquet(S+'simold_pairs.parquet'); Rn=pd.read_parquet(S+'rand.parquet')
FB=[0,.4,.5,.6,.7,.75,.8,.85]
for d in (D,M): d['fm']=d[['f_min1','f_min2']].max(axis=1)
for d in (P,Q): d['fm']=d[['f1','f2']].max(axis=1)
print('kept without f<.85:',(D.kept&(D.fm>=.85)).sum(),'point_like but f<.85',(~D.kept&(D.fm<.85)).sum())
for a in 'AC':
    N=O.N[a,'all']
    for lo,hi in ((0,60),(60,120),(120,400)):
        d=D[(D.arm==a)&D.sep.between(lo,hi)&D.kept]; m=M[(M.arm==a)&M.sep.between(lo,hi)&M.kept]; off=d[abs(d['dt'])>240]
        h=1e5*np.histogram(d.fm,FB)[0]/N; f=lambda q,k=None:np.histogram(q.fm[(q.arm==a)&q.sep.between(lo,hi)&((q.kind==k) if k else True)],FB,weights=q.w[(q.arm==a)&q.sep.between(lo,hi)&((q.kind==k) if k else True)])[0]
        print(a,lo,hi,'data',h.round(1),'+-',(1e5*np.sqrt(np.histogram(d.fm,FB)[0])/N).round(1)[-3:],'\n      |dt|>240',(1e5*np.histogram(off.fm,FB)[0]/N).round(1),'\n      sim el ',(f(P,'pair')+f(Q)).round(1),' sim X (x1)',f(P,'xray').round(1),'muons (norm to data)',(np.histogram(m.fm,FB)[0]/len(m)*h.sum()).round(1))
