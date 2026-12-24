"""pair fraction vs time with the dead-time-free shares: f = [C pC rC + B pB rB + X pX rX]/[..] + R*T_acc"""
import numpy as np,pandas as pd
from scipy.optimize import least_squares
import sys; Bn=np.array([12,15,18,21,24,27,30]); cap=np.array([3140,1520,750,416,229,104.]); tc=.5*(Bn[1:]+Bn[:-1])
R=pd.read_csv('/media/ucla/work/ntof_pass2/ana/same_chamber/cmp_he055e49/cmp_tof_fraction.csv')
for a,pB in (('A',.72),('C',.61)):
  for pC in (.40,.50):
    for cs in (.8,1,1.25):
      d=R[(R.arm==a)&(R.lo>=12)]; t=.5*(d.lo+d.hi).to_numpy(); y=100*d.frac.to_numpy(); e=100*d.err.to_numpy()
      C=cs*1520*(t/16.5)**-4.1*pC; B=910*np.exp((27.5-t)/29.14)*pB; tot=C+B+25*pB; acc=100*(1520*(t/16.5)**-4.1+910*np.exp((27.5-t)/29.14))*.25*.6*1e-6
      m=lambda q:(C*q[0]+(B+25*pB)*q[1])/tot+q[2]*acc
      s=least_squares(lambda q:np.r_[(m(q)-y)/e,(q[2]-1)/.7],[2,.4,1]); c=np.linalg.inv(s.jac.T@s.jac)
      print(f'{a} pC {pC} cap x{cs}: capture share of tracked at 13.5/17.5/27.5/45 ms {np.round((C/tot)[[0,1,3,6]],3)} | f_capture {s.x[0]:.2f}+-{c[0,0]**.5:.2f} %  f_late(12B+cosmics) {s.x[1]:.3f}+-{c[1,1]**.5:.3f} %  T_acc {s.x[2]:.2f} us chi2 {2*s.cost:.1f}/{len(t)-2}')
