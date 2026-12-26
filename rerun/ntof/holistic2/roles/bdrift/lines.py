"""lines.py -- B-D through-going lines: B's corrected tangent against the straight line joining the B and D positions.  Angle of the line does not use B's drift.  CX, CY: factors from the pointing calibration (scale.py)."""
import numpy as np,pandas as pd; from v0 import fit
CX,CY=1.056,1.045
b=pd.read_parquet('cache/bs.parquet',columns=['run','tag','ev','ti','ms','t','x_local','y_local','x_w','y_w','v','v_sd','test','x_t0','y_t0']); D=pd.read_parquet('cache/trk_D.parquet',columns=['tag','ev','x_local','y_local','tanx','tany','gated'],filters=[('gated','==',True)])
m=b[(b.ms>12)].merge(D.drop(columns='gated'),on=['tag','ev'],suffixes=('','_D')); zb=m.x_local-15.75; zd=15.5-m.x_local_D; m['lx']=-(zd-zb)/478.2; m['ly']=-(m.y_local_D-m.y_local)/478.2; m['tx']=m.x_w*1000/m.v/CX; m['ty']=-m.y_w*1000/m.v/CY
m['ex']=m.tanx-m.lx; m['ey']=m.tany+m.ly   # tany_D = dy/dX, line ly = -dy/dX
print(len(m)); print('D minus line sign check',np.median(abs(m.tanx-m.lx)),np.median(abs(m.tany+m.ly)),np.median(abs(m.tany-m.ly)))
m.to_parquet('cache/lines.parquet'); g=m[(abs(m.ex-0)<.1)&(abs(m.ey)<.1)&((m.lx.abs()>.0))]; print('D on line',len(g)); 
import sys
for v0,v1 in ((24,40),(18,24),(14,18),(10,14),(7,10),(4,7)):
    q=g[(g.v>=v0)&(g.v<v1)]
    for p in 'xy':
        l=q['l'+p].to_numpy(float); t=q['t'+p].to_numpy(float); k=abs(t-l)<.35; 
        if len(q)<40: continue
        f=fit(l,t); r=t[k]-l[k]; print(f'v{v0}-{v1} {p} n={len(q)} slope {f[0]:.3f}+-{f[3]:.3f} off {f[1]:.4f} core {f[2]:.4f} |r|<.1 {np.mean(abs(t-l)<.1):.3f} med|r| {np.median(abs(t-l)):.3f} rms|l| {np.std(l):.3f}')
    # speed scale from the lines themselves
