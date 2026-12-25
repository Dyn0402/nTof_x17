from fit2 import *; from scipy.optimize import nnls
b=np.r_[np.arange(2,12,1.),np.arange(12,30.1,3)]
for c in('ncapture_wall_al','ncapture_elsewhere'):
    y,e=g4cap(b,.1,1.,cap=c); e=np.maximum(e,1e-3); X=np.stack([shape(b,.5),shape(b,0.),shape(b/1.05,0.)],1); n=X.sum(0); 
    for u in([0],[1],[0,1]): x,r=nnls((X/n)[:,u]/e[:,None],y/e); print(c,['thin','black'][u[0]] if len(u)<2 else 'thin,black',x.round(2),'chi2 %.0f/%d'%(r**2,len(y)-len(u)))
