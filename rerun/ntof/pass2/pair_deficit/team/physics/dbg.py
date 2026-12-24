import numpy as np
z=np.load('dn_conv.npz'); c=z['c']; cap=z['cap']; ncap=len(cap)*4   # 12 files / 3
q=c[c[:,13]<3]; h=q[q[:,0]>7.6]; print('G4: Al captures',ncap,'capsule conversions/capture',len(q)/ncap,'7.7 line',len(h)/ncap)
r=np.hypot(cap[:,0],cap[:,2]); print('G4 capture y quantiles',np.quantile(cap[:,1],[.1,.25,.5,.75,.9]).round(1),'mean r',r.mean(),'mean y',cap[:,1].mean())
x=h[:,4]/(h[:,4]+h[:,5]); print('G4 e- share quantiles',np.quantile(x,[.05,.25,.5,.75,.95]).round(3)); print('G4 opening angle quantiles',np.quantile(h[:,6],[.1,.25,.5,.75,.9]).round(1),'n',len(h))
