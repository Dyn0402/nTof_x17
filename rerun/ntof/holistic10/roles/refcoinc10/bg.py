import pandas as pd,numpy as np; r=pd.read_csv('../refcap10/data.csv'); q=r[(r.lo>=3)&(r.hi<=16)&(r.cl=='par')].groupby(['arm','sel'])[['raw','un','late','cap']].sum().unstack('arm'); print(q['cap'].round(4)); 
for a in'AC':
    c=q['cap'][a]; print(a,'on',c['on'],'off',c['off'],{k:c[k] for k in c.index if k[0]=='b'})
