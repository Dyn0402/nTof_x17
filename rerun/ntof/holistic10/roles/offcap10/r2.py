import pandas as pd,numpy as np
for v in('new','old'):
    d=pd.read_parquet(f'room_{v}.parquet'); d=d[(d.kind!=3)&d.ms.between(3,16)]; d['wt']=d.w*d.trig; f=lambda g:g.agg(w=('wt','sum'),e=('wt',lambda v:(v**2).sum()**.5),n=('trig','sum'))
    print(v); print(f(d.groupby(['off','s'])).round(3).to_string()); d['E']=np.where(d.E0<2,'<2 eV','>2 eV'); print(f(d.groupby(['off','E','reg'])).round(3).to_string()); o=d[d.off&(d.reg!='target')].copy(); o['name']=o.name.str[:24]; print(f(o.groupby('name')).sort_values('w',ascending=False).head(25).round(3).to_string()); print(f(o.groupby('Z')).sort_values('w',ascending=False).round(3).to_string())
