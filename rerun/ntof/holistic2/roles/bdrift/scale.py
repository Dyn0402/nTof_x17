"""scale.py -- slope of the calibrated tangent against position for late wall-confirmed A, C, D tracks (the same regression as B), and core widths about the pointing line in the same slices of time."""
import numpy as np,pandas as pd; from v0 import fit
W=dict(A=239.6,B=239.1,C=239.1,D=239.1)
for a in 'ACD':
    d=pd.read_parquet(f'cache/trk_{a}.parquet',columns=['run','sub','ms','x_local','y_local','tanx','tany','x_w','y_w',f'wall_{a}','gated'],filters=[('gated','==',True),('ms','>=',20 if a!='D' else 27),('run','>=',84)]); d=d[d[f'wall_{a}']&~d['sub'].str.startswith('cos')&(d.x_local.abs()<130)&(d.y_local.abs()<130)]
    for lo,hi in ((20,30),(30,45),(45,76)):
        g=d[(d.ms>=lo)&(d.ms<hi)].iloc[:60000]; X=g.x_local.to_numpy(float)/W[a]; Y=g.y_local.to_numpy(float)/W[a]; f=fit(X,g.tanx.to_numpy(float)); h=fit(Y,g.tany.to_numpy(float)); u=fit(X,g.x_w.to_numpy(float)*1000); z=fit(Y,g.y_w.to_numpy(float)*1000)
        print(a,lo,hi,len(g),f'tanx slope {f[0]:.4f}+-{f[3]:.4f} core {f[2]:.4f} x0 {-f[1]/f[0]*W[a]:.1f} | tany {h[0]:.4f}+-{h[3]:.4f} core {h[2]:.4f} y0 {-h[1]/h[0]*W[a]:.1f} | v x {u[0]:.2f} y {z[0]:.2f} ratio v/slope {u[0]/f[0]:.2f} {z[0]/h[0]:.2f}')
d=pd.read_parquet('cache/bs.parquet',columns=['run','ms','x_local','y_local','x_w','y_w','v','wall_B','test','low_charge']); d=d[d.wall_B&(d.x_local.abs()<130)&(d.y_local.abs()<130)]
for lo,hi in ((15,20),(20,30),(30,45),(45,76)):
    for v0,v1 in ((24,40),(14,24),(8,14)):
        g=d[(d.ms>=lo)&(d.ms<hi)&(d.v>=v0)&(d.v<v1)]; X=g.x_local.to_numpy(float)/239.1; Y=g.y_local.to_numpy(float)/239.1; f=fit(X,g.x_w.to_numpy(float)*1000/g.v.to_numpy()); h=fit(Y,-g.y_w.to_numpy(float)*1000/g.v.to_numpy()); print('B',lo,hi,f'v{v0}-{v1}',len(g),f'x {f[0]:.3f}+-{f[3]:.3f} core/slope {f[2]/f[0]:.4f} x0 {-f[1]/f[0]*239:.1f} | y {h[0]:.3f}+-{h[3]:.3f} core/slope {h[2]/h[0]:.4f} y0 {-h[1]/h[0]*239:.1f}')
