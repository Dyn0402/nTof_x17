import numpy as np,pandas as pd
O=pd.read_parquet('cache/state.parquet',columns=['run','sub','bunch','v','since','Ileak','t']); O['sub']=O['sub'].astype(str); E=pd.read_parquet('cache/ev.parquet'); E=E[E.coinc_B&(E.ms>=25)].drop(columns='t'); E['sub']=E['sub'].astype(str); E=E.merge(O,on=['run','sub','bunch'])
for nm,g in (('leak<0.1',E[E.Ileak<.1]),('0.6-1.2',E[E.Ileak.between(.6,1.2)]),('>2.5',E[E.Ileak>2.5])):
    print(nm,'by v',[(f'{a}-{b}',round(q.has.mean(),3),len(q)) for a,b in ((0,2),(2,4),(4,6),(6,8),(8,11),(11,14),(14,17),(17,20),(20,23),(23,26),(26,29),(29,31),(31,34)) for q in [g[(g.v>=a)&(g.v<b)]] if len(q)>50])
    print('   first seconds',[(f'{a}-{b}s',round(q.has.mean(),3)) for a,b in ((0,3),(3,6),(6,10),(10,15),(15,20),(20,30),(30,45),(45,60),(60,120)) for q in [g[(g.since>=a)&(g.since<b)&(g.v>5)]] if len(q)>50])
