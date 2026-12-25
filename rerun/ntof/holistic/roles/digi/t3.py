import pandas as pd,numpy as np
D=pd.read_parquet('probe.parquet')
for a in 'AC':
    d=D[D.probe==a]; print(a,'any good track in the probe chamber %.3f'%d.dr.notna().mean(),{R:round((d.dr<R).mean(),3) for R in(30,50,70,100,150,250)})
    t=np.maximum(abs(d.tnx),abs(d.tny)); b=pd.cut(t,[0,.05,.1,.15,.2,.25,.3,.35,.4,.45]); print(d.dr.notna().groupby(b,observed=True).agg(['mean','size']).round(3).T.to_string())
