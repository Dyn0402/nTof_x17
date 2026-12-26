"""stackcmp.py -- scint_stack efficiencies of run_110 + run_114 with the old and the complete n_TOF export (same tracks). -> stackcmp.csv"""
import pandas as pd,numpy as np; H='/media/ucla/work/ntof_pass2/holistic2/escale/stack/'; O=[]
for a in 'AC':
    o,n=[pd.read_parquet(H+f'{v}/ana/eff_{a}.parquet') for v in('old','new')]; key=[c for c in o.columns if o[c].dtype==object or str(o[c].dtype) in('category','string','str')]; val=[c for c in o.columns if c not in key]; 
    pass
    m=o.merge(n,on=key,suffixes=('_o','_n')); m['arm']=a; O.append(m)
M=pd.concat(O); M.to_csv(H+'../stackcmp.csv',index=False); print(M.columns.tolist())
for v in('old','new'):
    t=pd.concat([pd.read_parquet(H+f'{v}/tracks/stack_{r}.parquet') for r in('run_110','run_114')]); l=t[t.t_since_flash_ns>1e7]; hit=l.filter(regex=r'^(w\d|p\d|l)_amp_on').notna().any(axis=1); print(v,len(l),'late tracks with any hit in own arm',round(hit.mean(),4),'hw own arm',round(np.mean([getattr(q,'hw_'+q.arm) for q in l.itertuples()]),4))
q=M[(M['sample']=='all_late')&(M.n_n>2000)]; q=q.assign(d=q.eff_n-q.eff_o); print(q[['arm','layer','probe','n_o','n_n','eff_o','eff_n','d','err_n']].round(4).to_string()); print('largest |d|',q.d.abs().max(),'median',q.d.abs().median())
for a in 'AC':
    o,n=[pd.read_parquet(H+f'{v}/ana/eff_map_{a}.parquet') for v in('old','new')]; k=[c for c in o.columns if c in('layer','probe','sample','ix','iy','x','y','u','v','cell')]; m=o.merge(n,on=k,suffixes=('_o','_n')); e=[c for c in o.columns if c=='eff'][0]; m=m[(m.n_n>200)] if 'n_n' in m else m; print(a,'map cells',len(m),'weighted mean difference',round(np.average(m[e+'_n']-m[e+'_o'],weights=m.n_n),5),'rms',round((m[e+'_n']-m[e+'_o']).std(),4),'expected stat rms per cell ~',round(np.sqrt((m[e+'_n']*(1-m[e+'_n'])).clip(0)/m.n_n*(1-m.n_o/m.n_n).clip(0)/(m.n_o/m.n_n)).median(),4))
