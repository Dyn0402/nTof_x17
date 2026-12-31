"""r3.py -- tracks in random windows: windows where both views have < 60 hits wider than 150 ns; track = a cluster of >= 4 strips and > QM in both views"""
import pandas as pd,numpy as np
d=pd.read_parquet('rand.parquet'); d=d[~d.flash&(d.dt<31)]; pd.set_option('display.width',250)
d['tb']=pd.cut(d.dt,[0,5,8,11,14,18,24,31]); d['quiet']=(d.nu<60)&(d.nv<60)
for QM in (2000,6000):
    d['trk']=(d.cu>0)&(d.cv>0)&(d.cqu>QM)&(d.cqv>QM); q=d[d.quiet]; g=q.groupby(['run','det','tb'],observed=True).trk.agg(['size','sum']).reset_index(); g['rate/us']=(g['sum']/g['size']/1.9).round(4); print(QM); print(g.pivot(index=['run','det'],columns='tb',values='rate/us').to_string()); print(g.groupby(['run','det'])[['size','sum']].sum().T.to_string())
