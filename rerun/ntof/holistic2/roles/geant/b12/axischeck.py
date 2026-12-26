"""axischeck.py -- does beamweight.py put the PIPE AXIS (origin of the EAR2 profile histogram) or the centroid at the offset?  Uses my P(), the decay-point list (10,4.5) and capsule_b12_fit.dens (the function of the pose fit)."""
import sys,numpy as np,pandas as pd; sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17'); import beamweight as BW; from sept26_prelim_analysis import capsule_b12_fit as F
x=.5*(BW.XE[1:]+BW.XE[:-1]); z=.5*(BW.ZE[1:]+BW.ZE[:-1]); H=BW.H; cx,cz=(H.sum(1)*x).sum(),(H.sum(0)*z).sum(); print('centroid of my P about its origin %.2f %.2f mm (yield/ref_yield: -3.55, +0.30)'%(cx,cz))
g=np.arange(-30,31,1.); X,Z=np.meshgrid(g,g,indexing='ij'); p=BW.P(X+.01,Z+.01); q=F.dens(X.ravel()+.01,Z.ravel()+.01).reshape(X.shape); print('pose-fit density: centroid %.2f %.2f'%((q*X).sum()/q.sum(),(q*Z).sum()/q.sum()),'mine on the same grid %.2f %.2f'%((p*X).sum()/p.sum(),(p*Z).sum()/p.sum()),'correlation of the two maps %.4f'%np.corrcoef(p.ravel(),q.ravel())[0,1])
A=pd.read_csv('b12_cfrp_ear2_pose1226.csv')
for pl in((10,4.5),(10.9,7.0),(12,6),(6,0)):
    w=BW.weight(A.x_mm,A.z_mm,pl); v=F.dens(A.x_mm-BW.CAP[0]-pl[0],A.z_mm-BW.CAP[1]-pl[1])/np.maximum(F.dens(A.x_mm-BW.CAP[0]-10,A.z_mm-BW.CAP[1]-4.5),1e-12); m=lambda w:((w*A.x_mm).sum()/w.sum(),(w*A.z_mm).sum()/w.sum())
    print(pl,'mean 12B place, my weight %.2f %.2f | pose-fit density %.2f %.2f'%(*m(w),*m(np.asarray(v))),'effective statistics %.3f'%(w.sum()**2/(w**2).sum()/len(w)))
