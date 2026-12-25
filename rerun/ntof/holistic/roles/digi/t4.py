import pandas as pd,numpy as np
for a in 'CA':
    x=pd.read_parquet(f'evtest_{a}.parquet'); e=pd.read_parquet(f'evnoise_{a}.parquet'); e['nh']=e.nhit_x+e.nhit_y; x=x.merge(e[['base','eid','nh']],left_on=['base','ov'],right_on=['base','eid']); p=x.pivot_table(index='key',columns='base',values='hit',aggfunc='first').astype(float)
    for u,v in (('L','Q'),('F','Q'),('L','F')): d=p[u]-p[v]; print(a,u,'-',v,'%.3f +- %.3f'%(d.mean(),d.std()/len(d)**.5))
    l=x[x.base=='L']; print('  lost base without hits',l[l.nh<=4].hit.agg(['mean','size']).round(3).tolist(),'with hits',l[l.nh>4].hit.agg(['mean','size']).round(3).tolist())
