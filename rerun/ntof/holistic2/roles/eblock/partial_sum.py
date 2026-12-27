import pandas as pd,glob,numpy as np
T=pd.concat(map(pd.read_parquet,glob.glob('partial_run_104*_*.parquet'))); T['era']=pd.cut(T.ms,[0,1.4,1.9,2.9,3.9,4.6,40],labels=['1-1.5','1.5-2','2-3','3-4','4-4.5','late'])
g=T.groupby(['arm','ded','era','cls','wall'],observed=True)[['n','hits']].sum().unstack('wall'); n1,n0,h1,h0=g[('n',True)],g[('n',False)],g[('hits',True)],g[('hits',False)]
s=1e4*(h1/n1-h0/n0); e=1e4*np.sqrt((h1/n1**2+h0/n0**2).astype(float)*5); r=pd.DataFrame(dict(s=s,e=e)).round(0); r['v']=r.s.map('{:.0f}'.format)+'+-'+r.e.map('{:.0f}'.format); print('signal strips per 1e4 channel-triggers, own wall minus no wall'); print(r.v.unstack('cls').to_string())
