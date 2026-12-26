"""clock.py -- wall-clock time of every recorded production trigger: DREAM 10 ns time stamp + one offset per sub-run from the n_TOF index (local time of each joined bunch, truncated to 1 s).
-> cache/clock.csv (run, subrun, t0 [epoch s, local time as in hv_monitor], rms of the residual, hv log start/end relative)"""
import pandas as pd,numpy as np
M='/media/ucla/work/ntof_pass2/holistic/match/'
b=pd.read_parquet(M+'bursts.parquet'); b=b[b.bunch.notna()]; b['nt']=b.nt.astype(int); b['BunchNumber']=b.bunch.round().astype(int)
x=pd.read_parquet(M+'ntof_index.parquet').rename(columns={'ntof_run':'nt'}); d=x.Date.to_numpy(); t=x.Time.to_numpy()
x['w']=pd.to_datetime(pd.DataFrame(dict(year=2000+(d//10000)%100,month=(d//100)%100,day=d%100,hour=t//10000,minute=(t//100)%100,second=t%100))).astype('datetime64[ns]').astype('int64').to_numpy()/1e9+.5
b=b.merge(x[['nt','BunchNumber','w']],on=['nt','BunchNumber'],how='left'); print('without index time',b.w.isna().sum()); b['s']=b.ts*1e-8; b['o']=b.w-b.s
H=pd.read_parquet('cache/hv.parquet',columns=['t','run','subrun']); H['s']=H.t.astype('datetime64[ns]').astype('int64')/1e9; h=H.groupby(['run','subrun'],observed=True).s.agg(['min','max']); R=[]
for (r,s),g in b.groupby(['run','subrun']):
    o=g.o.median(); k=(int(r[4:]),s); R.append((k[0],s,o,(g.o-o).std(),(g.o-o).abs().max(),h.loc[k,'min']-(o+g.s.min()),h.loc[k,'max']-(o+g.s.max()),g.s.max()-g.s.min(),len(g)))
R=pd.DataFrame(R,columns='run subrun t0 rms worst hvstart_minus_first hvend_minus_last span n'.split()); R.to_csv('cache/clock.csv',index=False,float_format='%.3f'); print(R.describe().round(2).to_string()); print(R.sort_values('worst').tail(5).to_string()); print(R[R.run.isin([81,162])].to_string())
