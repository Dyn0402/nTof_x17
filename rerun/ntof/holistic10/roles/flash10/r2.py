import pandas as pd,numpy as np
d=pd.read_parquet('rand.parquet'); d=d[~d.flash&(d.dt<32)]; d['tb']=pd.cut(d.dt,[0,4,8,12,16,20,25,32]); d['both']=(d.cu>0)&(d.cv>0); d['any1']=(d.cu>0)|(d.cv>0)
pd.set_option('display.width',250); d['qs']=(d.cqu+d.cqv)*d.both; d['qa']=d.qu+d.qv
g=d.groupby(['run','det','tb'],observed=True).agg(n=('ev','size'),nu=('nu','median'),nv=('nv','median'),any1=('any1','mean'),both=('both','mean'),cu=('cu','mean'),cv=('cv','mean'),qs=('qs','mean'),qa=('qa','mean'),q9=('qa',lambda x:x.clip(upper=x.quantile(.98)).mean())).round(3); print(g.to_string())
