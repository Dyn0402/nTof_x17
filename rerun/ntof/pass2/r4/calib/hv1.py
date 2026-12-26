import pandas as pd,numpy as np
D=pd.read_parquet('cache/hv.parquet'); pd.set_option('display.width',220)
print('nan rows',D.isna().any(axis=1).sum()); g=D.groupby(['run','subrun'],observed=True).t; print('step quantiles',g.diff().dt.total_seconds().quantile([.5,.99,.999,1]).tolist())
for a in 'ABCD':
    for k in ('dr','rs'):
        for p in (True,False):
            d=D[D['prod']==p]; v=d[f'{a}_{k}_vmon']; print(a,k,'prod' if p else 'cos','v0',d[f'{a}_{k}_v0'].value_counts().head(5).to_dict(),'power',d[f'{a}_{k}_power'].value_counts().to_dict(),'vmon q',v.quantile([0,1e-4,1e-3,.01,.5,.99,1]).round(2).tolist(),'imon q',d[f'{a}_{k}_imon'].quantile([0,.01,.5,.99,.999,1]).round(3).tolist())
