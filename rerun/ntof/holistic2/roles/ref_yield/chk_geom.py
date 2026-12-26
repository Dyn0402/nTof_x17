"""chk_geom.py -- yield's geom.column puts the CENTROID of the fast beam at the fitted offset; the pose fit (capsule_b12_fit.source) puts the PIPE AXIS there. Effect on the carbon column."""
import os,sys; os.chdir('/media/ucla/work/ntof_pass2/holistic2/yield'); sys.path.insert(0,'.'); import numpy as np,geom as G
z=G.z; c=np.arange(-44.5,45); H=z['july2021_19.475']; cx,cz=(H.sum(1)*c).sum(),(H.sum(0)*c).sum(); print('centroid of the fast beam from the pipe axis (mm)',cx.round(2),cz.round(2),'rms',((H.sum(1)*(c-cx)**2).sum()**.5).round(2),((H.sum(0)*(c-cz)**2).sum()**.5).round(2))
for n,ax,az,off in(('(6,0)',-.0815,.0973,(6,0)),('(10,4.5)',-.02,.111,(10,4.5)),('(12,6)',-.01,.13,(12,6))):
    a=G.column(ax,az,off)[0]*2.283e7; b=G.column(ax,az,(off[0]+cx,off[1]+cz))[0]*2.283e7; print(n,'atoms per pulse: centroid at offset',round(a),'| pipe axis at offset',round(b),'ratio',round(b/a,3))
