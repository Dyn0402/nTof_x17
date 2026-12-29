import numpy as np,pandas as pd
rng=np.random.default_rng(1); sm=lambda e:e*(1+.17*rng.standard_normal(e.shape)/np.sqrt(np.maximum(e,.05)))
EB=[.6,.8,1,1.3,1.6,2,2.5,3,3.5,4.5]
for s in('nph','npn','b4n'):
    d=pd.read_parquet(f'dec_{s}.parquet'); d=d[(d.A==28)&d.Z.isin([13,14])]; h=0
    for c in('p0','p1'):
        for r in range(4): h=h+np.histogram(sm(d[c].to_numpy().astype(float)),EB,weights=d.w/4)[0]
    print(s,'per pulse',dict(zip(EB,h.round(0))),'1-4.5:',h[2:].sum().round(0))
    q=d[d[['p0','p1']].max(axis=1)>1]; print(' by source energy decade of the beam neutron',q.groupby('lo').w.agg(['sum','size']).round(0).T.to_string()); print(' arms DBAC',q.groupby('arm').w.sum().round(0).tolist())
    t=pd.read_parquet(f'tal_{s}.parquet'); al=t[(t.kind==4)&(t.Z==13)&(t.A==28)]; print(' 28Al nuclei made per pulse',al.nw.sum().round(0),'| captures on Al',t[(t.kind==1)&(t.Z==13)].nw.sum().round(0)); g=al.groupby(['name','mat']).nw.sum().sort_values(ascending=False).head(14); print(g.round(0).to_string())
