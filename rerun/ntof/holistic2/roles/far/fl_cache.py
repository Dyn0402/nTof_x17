"""fl_cache.py -- all late (>= 12 ms) triggers of match/flags3 with both walls of an opposite pair hit -> cache/fl_AC.parquet, fl_BD.parquet"""
import glob,os,numpy as np,pandas as pd
O={'AC':[],'BD':[]}
for f in sorted(glob.glob('../../holistic/match/flags3/run_*.parquet')):
    n=os.path.basename(f)[:-8]; run=int(n.split('_')[1]); sub=n.split('_',2)[2]
    if run<84: continue
    for p in O:
        a,b=p; c=['eventId','t_ns','arm','ntof_run']+[f'{k}_{x}' for x in p for k in('wmv','tw','wg','wboth','pmv','tp','pb')]
        d=pd.read_parquet(f,columns=c); d=d[(d.t_ns>8e6)&(d[f'wmv_{a}']>15)&(d[f'wmv_{b}']>15)]; d=d.rename(columns={f'{k}_{x}':f'{k}{i}' for i,x in enumerate(p) for k in('wmv','tw','wg','wboth','pmv','tp','pb')}); O[p].append(d.assign(run=run,sub=sub))
for p in O: d=pd.concat(O[p],ignore_index=True); d['dw']=d.tw0-d.tw1; d.to_parquet(f'cache/fl_{p}.parquet'); print(p,len(d),d.dw.describe().round(2).to_dict())
