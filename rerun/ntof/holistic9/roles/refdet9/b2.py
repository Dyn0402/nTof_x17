import pandas as pd,numpy as np
g=pd.read_csv('../gainmem/gain_model.csv'); print(g.head(14).assign(t=pd.to_datetime(g.u,unit='s')).to_string())
p=pd.read_parquet('../gainmem/pulses.parquet'); print(p.head(3),len(p)); 
c=[k for k in p.columns if p[k].dtype!=object and p[k].median()>1e9]; print(c)
if c: print(pd.to_datetime(p[c[0]].min(),unit='s'))
T=pd.read_csv('eff.csv'); T=T[T.tag=='loose']; T['when']=pd.to_datetime(T.acq.str.extract(r'__(\d{6}_\d\dH\d\d)')[0],format='%y%m%d_%HH%M'); print(T[(T['view']=='x')&(T.ch=='A')].groupby('run').when.agg(['min','max'])); z=T[(T['view']=='x')&(T.ch=='A')&(T.run=='run_76')].sort_values('when'); print(z[['when','Vm','Vd','eff']].iloc[::3].to_string())
