import numpy as np,pandas as pd
e=np.r_[4:30:1.,30:76:5.]; H={}
G=pd.read_parquet('cache/trg.parquet',columns=['run','ms','wall_A','wall_C','wall_D','plastic_A','plastic_C','plastic_D','is_flash','n_coinc_arms']); G=G[(G.run>=84)&(G.is_flash!=1)]
for a in 'ACD':
    d=pd.read_parquet(f'cache/far_{a}.parquet',columns=['tag','ev','ms','s','cosmic','run',f'wall_{a}',f'coinc_{a}']); d=d[~d.cosmic&(d.run>=84)&d[f'wall_{a}']]
    n=np.histogram(d.ms[d.s.abs()<40],e)[0]; w=np.histogram(d.ms[d.s.abs().between(80,160)],e)[0]*.5  # rough flat background under the peak
    t=np.histogram(G.ms[G[f'wall_{a}'].fillna(False).astype(bool)&G[f'plastic_{a}'].fillna(False).astype(bool)],e)[0]; H[a]=(n-w)/t; H[a+'n']=n-w; H[a+'t']=t
R=pd.DataFrame(dict(t0=e[:-1],A=H['A'],C=H['C'],D=H['D'],DA=H['Dn']/H['An'],CA=H['Cn']/H['An'],tDA=H['Dt']/H['At'],tCA=H['Ct']/H['At'])); print(R.round(3).to_string()); R.to_csv('trackfrac_time.csv',index=False)
