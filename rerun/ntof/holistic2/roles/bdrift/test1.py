"""test1.py -- held-out test of the velocity: slope of the fitted speed against position (x and y view) divided by the predicted v, in bins of predicted v.  Test sample = odd runs + odd sub-runs of even runs."""
import numpy as np,pandas as pd; from v0 import fit
O=pd.read_parquet('cache/state.parquet',columns=['run','sub','bunch','v','v_sd','age']); 
d=pd.read_parquet('cache/b.parquet'); d=d[~d.cos&d.t.notna()].merge(O,on=['run','sub','bunch'],how='inner'); s=d['sub'].str[-4:].astype(int); d['test']=(d.run%2==1)|(s%2==1); d.to_parquet('cache/bs.parquet'); print(len(d))
d=d[(d.ms>=20)&d.wall_B&(d.x_local.abs()<130)&(d.y_local.abs()<130)]
def row(g):
    X=(g.x_local.to_numpy(float)-13)/239.1; Y=(g.y_local.to_numpy(float)+30)/239.1; tx=g.x_w.to_numpy(float)*1000/g.v.to_numpy(); ty=-g.y_w.to_numpy(float)*1000/g.v.to_numpy()
    a=fit(X,tx); b=fit(Y,ty); return f'x {a[0]:.3f}+-{a[3]:.3f} core {a[2]:.3f} x0 {a[1]*239:.1f} | y {b[0]:.3f}+-{b[3]:.3f} core {b[2]:.3f} | in 0.15: x {np.mean(abs(tx-X)<.15):.3f} y {np.mean(abs(ty-Y*.86)<.15):.3f}'
e=[2,3,4,5,6,7,8,9,10,12,14,16,18,20,23,26,29,34]
for nm,q in (('test',d[d.test]),('tuning',d[~d.test])):
    print(nm); [print(f'  v {lo}-{hi} n={len(g)}',row(g)) for lo,hi in zip(e[:-1],e[1:]) if len(g:=q[(q.v>=lo)&(q.v<hi)])>100]
print('test, v>12, by run group'); q=d[d.test&(d.v>12)]
for lo,hi in ((79,82),(84,89),(90,103),(104,109),(110,115),(116,117),(118,119),(122,129),(130,133),(135,144),(145,146),(147,148),(150,153),(154,155),(156,157),(158,161),(162,162)):
    g=q[q.run.between(lo,hi)]; 
    if len(g)>150: print(lo,hi,len(g),row(g))
