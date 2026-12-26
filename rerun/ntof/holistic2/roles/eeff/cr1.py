from lib import *
d=pd.concat([pd.read_parquet(f'cache/x/{s}.parquet') for s in SUBS],ignore_index=True); d['probe']=np.where(d.arm=='A','C','A'); d.to_parquet('cache/xall.parquet')
print(len(d)); 
hit=(d.dd<70)
for p in 'AC':
    g=d[(d.probe==p)&hit&(d.ms>25)&(d.pn_on==1)]; b=np.log2(g.pb_on).astype(int); print(p,'probe pair place (g*2+bar): n, median wx, px, 5-95 of wx'); print(g.groupby(b).agg(n=('wx','size'),wx=('wx','median'),px=('px','median'),lo=('wx',lambda v:v.quantile(.05)),hi=('wx',lambda v:v.quantile(.95))).round(0).to_string())
    g=d[(d.arm==p)&(d.ms>25)&d.tb_on.isin([1,2,4,8])]; b=np.log2(g.tb_on).astype(int); print(g.groupby(b).twx.describe()[['count','5%','50%','95%']] if 0 else g.groupby(b).twx.quantile([.05,.5,.95]).unstack().round(0))
