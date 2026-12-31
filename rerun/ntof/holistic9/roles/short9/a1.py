"""a1.py -- 28Al (28Si incl.) of Geant4 chain 5, 3He: wall .5-1.2 and bar 1-3 pulses by volume"""
import os; os.chdir('/media/ucla/work/ntof_pass2/holistic9/refsoft'); from g4 import *; os.chdir('/media/ucla/work/ntof_pass2/holistic9/short9')
d=pd.read_parquet('../../holistic5/chain/dec_nph.parquet'); d=d[(d.A==28)&d.Z.isin([13,14])].reset_index(drop=True); O=obs(d,nr=6); d['name']=d.vol.map(V.name); d['mat']=d.vol.map(V.mat); K=.96*.86
for k in('w5','w3','b1'): d[k]=O[k]*d.w*K
d['n']=1; g=d.groupby(['name','mat']).agg(w5=('w5','sum'),b1=('b1','sum'),w3=('w3','sum'),n=('n','sum'),x=('x',lambda v:v.abs().median()),z=('z',lambda v:v.abs().median()),y=('y','median')).reset_index()
t=pd.read_parquet('../../holistic5/chain/tal_nph.parquet'); t=t[(t.kind==4)&(t.Z==13)&(t.A==28)].groupby('name').nw.sum()*K; g['dec']=g.name.map(t).fillna(0); g['w/b']=g.w5/g.b1; g['w/1000']=1000*g.w5/g.dec; print(g[['w5','b1','w3']].sum()); print(g.sort_values('w5',ascending=False).head(34).round(1).to_string()); g.to_csv('al28_vol.csv',index=False)
