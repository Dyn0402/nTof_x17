"""T2: pair fraction vs time as captures + 12B. R(t): tracked triggers per ms corrected with the trigtime live fraction is not needed: f(t) = fC*rC + (1-fC)*rB + acc; fC free per bin is degenerate, so model C/B ratio = K*(t/10)^-p*exp(+(t-10)/29.14)"""
import numpy as np,pandas as pd
from scipy.optimize import least_squares
R=pd.read_csv('/media/ucla/work/ntof_pass2/ana/same_chamber/cmp_he055e49/cmp_tof_fraction.csv')
for a in 'AC':
  for p in (3.,4.,5.):
    d=R[(R.arm==a)&(R.lo>=8)]; t=.5*(d.lo+d.hi).to_numpy(); y=100*d.frac.to_numpy(); e=100*d.err.to_numpy(); rho=d.rho.to_numpy()/3e4
    def m(q): K,rC,rB,b=q; x=K*(t/10)**-p*np.exp((t-10)/29.14); return (x*rC+rB)/(1+x)+b*rho
    # K degenerate with rC when x small: scan K
    for K in (.3,1,3):
        s=least_squares(lambda q:(m([K,*q])-y)/e,[2,.4,.05]); c=np.linalg.inv(s.jac.T@s.jac); print(a,'p',p,'K(C/B at 10 ms)',K,'rC %.2f+-%.2f rB %.3f+-%.3f acc %.3f chi2 %.1f/%d'%(s.x[0],c[0,0]**.5,s.x[1],c[1,1]**.5,s.x[2],2*s.cost,len(t)-3))
