import numpy as np,pandas as pd,matplotlib.pyplot as plt
O=pd.read_parquet('cache/state.parquet'); d=pd.read_parquet('cache/b.parquet',columns=['run','cos','t','ms','x_local','x_w','wall_B']); d=d[~d.cos&(d.ms>15)&d.wall_B]
f,ax=plt.subplots(5,1,figsize=(14,14))
for a,(r,h) in zip(ax,((116,10),(100,3),(86,5),(156,8),(147,3))):
    o=O[O.run==r]; t0=o.t.min()+h*3600; o=o[(o.t>t0)&(o.t<t0+5400)]; g=d[(d.run==r)&(d.t>t0)&(d.t<t0+5400)&((d.x_local-13).abs()>25)]
    a.plot((g.t-t0)/60,g.x_w*239100/(g.x_local-13),'r.',ms=2); a.plot((o.t-t0)/60,o.v,'b-',lw=1); a.fill_between((o.t-t0)/60,o.v-o.v_sd,o.v+o.v_sd,alpha=.3); q=o[o.dip>0]; a.plot((q.t-t0)/60,q.t*0+48,'kv'); a.set_ylim(-5,50); a.set_ylabel(f'run {r}')
f.tight_layout(); f.savefig('look2.png',dpi=65)
