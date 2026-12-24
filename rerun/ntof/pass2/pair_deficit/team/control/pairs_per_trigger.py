"""second-track events per TRIGGER (not per tracked event): pairs/trigger = sC(t) piC + sL(t) piL + acc.  sC from the dead-time-free clock.  No single-track share needed."""
import numpy as np,pandas as pd
from scipy.optimize import least_squares
z=np.load('../data/clock_pairs.npz'); t0=z['A'][:,0].astype(float)
R=pd.read_csv('/media/ucla/work/ntof_pass2/ana/same_chamber/cmp_he055e49/cmp_tof_fraction.csv')
W={'A':(.25,.72),'C':(.22,.61)}   # share of triggers in the arm, P(track|own trigger) late: only their product with the late counts sets the scale
for a in 'AC':
  d=R[(R.arm==a)&(R.lo>=12)]; ed=np.r_[d.lo,d.hi.iloc[-1]]; nt=np.histogram(t0,ed)[0].astype(float); late=d.lo.to_numpy()>=30
  scale=(d.n1[late].sum()/W[a][1])/nt[late].sum(); N=nt*scale               # triggers of this arm
  t=.5*(ed[1:]+ed[:-1]); y=d.n2.to_numpy()/N; e=np.sqrt(d.n2)/N; ps=d.n1.to_numpy()/N; print(a,'P(track|trigger) vs t',ps.round(3))
  for cs in (.85,1,1.15):
    # bin averages
    C=np.array([np.mean(cs*1520*(np.linspace(l,h,50)/16.5)**-4.1) for l,h in zip(d.lo,d.hi)]); B=np.array([np.mean(910*np.exp((27.5-np.linspace(l,h,50))/29.14)) for l,h in zip(d.lo,d.hi)]); T=C+B+25; sC=C/T
    pt=ps
    m=lambda q:sC*q[0]+(1-sC)*q[1]+pt*T*.25*.55*q[2]*1e-6
    s=least_squares(lambda q:np.r_[(m(q)-y)/e,(q[2]-1)/.5],[.005,.003,1]); c=np.linalg.inv(s.jac.T@s.jac)
    s1=least_squares(lambda q:((sC*q[0]+(1-sC)*q[1])-ps)[:]/.005,[.4,.7]).x
    print(f'  cap x{cs}: capture share of triggers {sC[[0,1,3,6]].round(3)} | pairs per capture trigger {100*s.x[0]:.3f}+-{100*c[0,0]**.5:.3f} %, per late trigger {100*s.x[1]:.3f}+-{100*c[1,1]**.5:.3f} % T_acc {s.x[2]:.2f} chi2 {2*s.cost:.1f}/{len(t)-2} | tracked per capture trigger {s1[0]:.3f}, per late trigger {s1[1]:.3f}')
