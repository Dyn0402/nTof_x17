import pandas as pd, numpy as np, pyarrow.parquet as pq
E=np.array([0,1,2,3,4,5,6,8,10,12,15,20,25,30,35,40,45,50,55,60,67,75,100,1000.])
t=pq.read_table('tracks.parquet',columns=['ev','run','subrun','bunch','arm','ms','g','dca_source_mm','q_total','n_coinc_arms','coinc_A','coinc_C','tanx','tany'],filters=[('g','=',True),('arm','in',['A','C'])]).to_pandas()
print('ms range',t.ms.quantile([0,.5,.9,.99,1]).to_numpy()); t['arm']=t.arm.astype(str)
npl=t.groupby(['run','subrun','bunch'],observed=True).ngroups; print('pulses with tracks',npl)
for a in 'AC':
    d=t[t.arm==a]; b=pd.cut(d.ms,E); G=d.groupby(b,observed=False)
    o=pd.DataFrame(dict(n=G.size())); o['per_ms_per_pulse']=o.n/np.diff(E)/npl
    for c in (20,40,80): o[f'src{c}']=G.dca_source_mm.apply(lambda s:(s<c).mean())
    o['dca_med']=G.dca_source_mm.median(); o['coinc_own']=G[f'coinc_{a}'].apply(lambda s:s.astype(float).mean()); o['q_med']=G.q_total.median()
    print(a); print(o.round(4).to_string())
