"""gapwhere.py -- where in the burst are the missing DREAM ids?"""
from common import *; import pandas as pd,numpy as np
g=pd.read_csv('idgaps.csv'); R=[]
for (run,sub),q in g.groupby(['run','subrun']):
    ev=pd.concat([pd.read_parquet(f,columns=['eventId','bunch','is_flash','t_dream_ns']).assign(nt=int(f.split('_')[-2])) for f in glob.glob(f'slimev/{run}_{sub}_2*_events.parquet')]).drop_duplicates('eventId').set_index('eventId')
    a=ev.reindex(q.before); c=ev.reindex(q.after)
    R.append(pd.DataFrame(dict(run=run,sub=sub,n=q.n.values,b0=a.bunch.values,b1=c.bunch.values,f0=a.is_flash.values,f1=c.is_flash.values,t0=a.t_dream_ns.values/1e6,t1=c.t_dream_ns.values/1e6)))
R=pd.concat(R); R.to_parquet('gapwhere.parquet')
R['kind']=np.select([R.b0.isna()|R.b1.isna(),(R.b0==R.b1)&(R.f0==1),(R.b0==R.b1),R.f1==1],['outside','after flash','inside burst','between bursts (next=flash)'],'other')
print(R.groupby('kind').n.agg(['size','sum','median','max'])); R['rn']=R.run.str[4:].astype(int)
print(R.pivot_table(index='rn',columns='kind',values='n',aggfunc='sum').fillna(0).astype(int))
i=R[R.kind=='inside burst']; print(i[['t0','t1','n']].describe()); print(np.histogram(i.t0,[0,1,2,5,10,20,40,80])); d=(i.t1-i.t0); print(d.describe())
x=R[R.kind.str.startswith('betw')]; print(x.t0.describe())
