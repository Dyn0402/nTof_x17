import numpy as np,pandas as pd; from v0 import fit; from gas import *
d=pd.read_parquet('cache/ileak.parquet'); w=water(33./R,700/GAP); e=[0,5,10,15,20,30,45,60,75,90,120,150,180,240,300,360,480,600]
for u,v in ((-.1,.1),(.6,1.2),(1.2,2.0),(2.6,5)):
    print('I',u,v)
    for lo,hi in zip(e[:-1],e[1:]):
        g=d[(d.s>=lo)&(d.s<hi)&(d.I>=u)&(d.I<v)]
        if len(g)<100: continue
        f=fit(g.x_local.to_numpy(float),g.x_w.to_numpy(float)*1000); a=f[0]*239.1/R; print(f'   {g.s.mean():5.0f} s v {a:.1f} V {Vofv(a,w):.0f} +- {abs(Vofv(a+f[3]*239.1/R,w)-Vofv(a,w)):.0f}')
