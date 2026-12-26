"""pos.py -- position of B against the D line in classes of velocity: residual = x_B - (extrapolation of the D track), slope against tan = height error of the reference plane; and efficiency against leakage/time."""
import numpy as np,pandas as pd; from v0 import fit
m=pd.read_parquet('cache/lines.parquet'); m=m[(m.ms>=26)]
# extrapolate D (local) to B's plane: line coordinate zb_pred = zd + tan*478 ; tan = tanx_D (local) = -dz/dX ; X goes from +239.1 to -239.1
m['rx']=(m.x_local-15.75)-((15.5-m.x_local_D)+m.tanx*478.2); m['ry']=m.y_local-(m.y_local_D-m.tany*478.2)
for v0,v1 in ((24,40),(14,24),(8,14),(5,8),(3,5),(0,3)):
    q=m[(m.v>=v0)&(m.v<v1)]; o=[]
    for p,s in (('x',1),('y',-1)):
        l=s*q['tan'+p].to_numpy(float); r=q['r'+p].to_numpy(float); k=abs(r-np.median(r[abs(r)<60]))<60; f=fit(l[k],r[k]); o.append(f'{p}: n {k.sum()} (in 60 mm: {k.mean():.2f}) offset {f[1]:.1f} slope {f[0]:.1f}+-{f[3]:.1f} mm width {f[2]:.1f} mm')
    print(v0,v1,' | '.join(o))
