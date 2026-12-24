"""pointing of G4 singles to the capsule (first-step direction), and lepton energy spectra per plastic threshold"""
import pandas as pd, numpy as np
g=pd.read_parquet('g4_tracklike.parquet'); MP=3.3494e6
g=g[(g.trig_arms!=0)&(g.tu.abs()<.5)&(g.tv.abs()<.5)]
p=g[['gx0','gy0','gz0']].to_numpy(float); d=g[['px0','py0','pz0']].to_numpy(float); d/=np.linalg.norm(d,axis=1)[:,None]
print('source y', g[g.ov=='He3Cap_Al'].oy.describe())
for ys in (-60,-30,0,30):
    s=np.array([0,ys,0.]); r=p-s; dca=np.linalg.norm(r-(r*d).sum(1)[:,None]*d,axis=1); print(ys,{c:round((dca<c).mean(),3) for c in(20,40,80)})
print('--- distance to the vertical AXIS, as dca_source_mm')
def dc(q):
    p=q[['gx0','gy0','gz0']].to_numpy(float); d=q[['px0','py0','pz0']].to_numpy(float)
    num=np.abs(p[:,0]*d[:,2]-p[:,2]*d[:,0]); return num/np.hypot(d[:,0],d[:,2])
g['dca']=dc(g)
W=.4751e6
for pt in (0,.5,.7,.9,1.1,1.3):
    q=g[(g.plas_eV>=pt*MP)]; print(pt,len(q),{c:round((q.dca<c).mean(),3) for c in(20,40,80)},'ke med',round(q.ke0.median(),2),'conv',round((q.op=='conv').mean(),3))
