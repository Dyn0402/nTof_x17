"""drift.py -- silicon monitor and pick-up per recorded proton against time, X17 runs. -> drift.csv"""
import pandas as pd,numpy as np
B=pd.read_parquet('bunch.parquet'); B=B[(B.run>=224269)&(B.run<=224718)&(B.PI>1e12)].copy()
for w in('th','ep','ev','kev'): B[w]=B[[f'{w}{k}' for k in range(1,5)]].sum(axis=1)
B['N']=B.th+B.ep+B.ev; r=B.groupby('run').agg(N=('N','sum'),PI=('PI','sum')); r=r.N/r.PI; bad=r.index[(r/r.median()-1).abs()>.05]; print('runs off by >5 % in SILI/PI',{int(k):round(r[k]/r.median(),3) for k in bad})
B=B[~B.run.isin(bad)]; B['pk']=B.area/B.PI; B['day']=pd.to_datetime(B.ps,unit='s' if B.ps.max()<1e11 else 'ns').dt.strftime('%m-%d')
E=[('02-10 Jul','07-01','07-10'),('11-21 Jul','07-11','07-21'),('22-25 Jul','07-22','07-25'),('26-27 Jul','07-26','07-27'),('28-31 Jul','07-28','07-31'),('1-6 Aug','08-01','08-06'),('7-10 Aug','08-07','08-10')]
T=B.PI.sum(); m={w:B[w].sum()/T for w in('N','th','ep','ev','kev')}; pm=B.pk.median(); O=[]
for n,a,b in E:
    z=B[(B.day>=a)&(B.day<=b)]
    if not len(z): continue
    d=dict(ep_=n,runs=z.run.nunique(),pulses=len(z),PI=z.PI.mean()/1e12)
    for w in m: q=z[w].sum()/z.PI.sum()/m[w]; d[w]=q; d['e'+w]=q/z[w].sum()**.5
    rr=z.groupby('run').apply(lambda x:x.N.sum()/x.PI.sum()/m['N'],include_groups=False); d['rms_run_N']=rr.std(); d['exp_rms']=(1/z.groupby('run').N.sum()**.5).median(); d['pk']=z.pk.median()/pm
    # per detector
    for k in range(1,5): d[f'd{k}']=(z[f'th{k}'].sum()+z[f'ep{k}'].sum()+z[f'ev{k}'].sum())/z.PI.sum()/((B[f'th{k}'].sum()+B[f'ep{k}'].sum()+B[f'ev{k}'].sum())/T)
    O.append(d)
O=pd.DataFrame(O); O.to_csv('drift.csv',index=False); print(O.round(4).T.to_string())
