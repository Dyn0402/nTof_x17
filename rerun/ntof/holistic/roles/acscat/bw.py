"""bw.py -- A-C events with a wall pulse in BOTH arms (no random part): opening angle in the signal cuts per side-band event, data (all windows) against Geant4 counter electrons with both walls > 0.15 MeV. -> bw.csv"""
import numpy as np,pandas as pd
J=pd.read_parquet('ac.parquet'); b=J[J.both]; O=[]
for w in ('8-12','12-25','25-76'):
    d=b[b.win==w]; n=d.sb.sum(); O.append(dict(win=w,sb=n,sig=d.sig.sum(),**{f'{a}-{c}':(d.sig&d.open.between(a,c)).sum() for a,c in((109,150),(150,160),(160,180))},mid=(d.sig&(d['T'].abs()<1)).sum()))
O=pd.DataFrame(O); O.loc['sum']=O.sum(numeric_only=True); print(O); S=np.load('g4_bw.npz'); 
for k in S.files: print(k,S[k].round(3))
O.to_csv('bw.csv')
