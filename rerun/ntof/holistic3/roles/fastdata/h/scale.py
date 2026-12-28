"""scale.py -- the plastics scale (scint_cal) was fitted to 12B spectra WITH the sheet. Which scale change makes the capsule spectrum without the sheet (cuts 3.3-7.75 MeV) equal in shape to the one with it, and what does the acceptance do then? Bound only."""
import pandas as pd,numpy as np
from scipy.optimize import least_squares
H=pd.read_csv('h/acc.csv'); H=H[H.cut!='hw'].assign(c=lambda d:d.cut.astype(float)); G=lambda s,k:H[(H.src==s)&(H.sheet==k)].sort_values('c'); f=lambda s,k:(lambda e,g=G(s,k):np.exp(np.interp(e,g.c,np.log(g.p))))
c=np.array([3.3,4,5,6,7]); w=G('C','w').p.to_numpy()[:5]; e=G('C','w').e.to_numpy()[:5]/w*2**.5+.01
o=least_squares(lambda p:(np.log(p[0]*f('C','n')(np.minimum(c*p[1],7.75)))-np.log(w))/e,[.8,1.05],x_scale=[1,.01]); print('norm %.3f, true energy at the nominal cut x %.3f, chi2 %.1f'%(o.x[0],o.x[1],2*o.cost)); s=o.x[1]
for k in 'CDS': print(k,'acceptance 3.3: with',round(float(f(k,'w')(3.3)),1),'without',round(float(f(k,'n')(3.3)),1),'without + rescaled cut',round(float(f(k,'n')(3.3*s)),1))
