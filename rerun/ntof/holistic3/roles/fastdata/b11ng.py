"""b11ng.py -- 12B per nominal pulse from 11B(n,g) in the 2.5 mm B4C disc: ENDF/B-VIII.0 11B(n,g), absorbed by 10B(n,a) along the path. Whole beam on the disc. -> printed"""
import sys,numpy as np,os
Y='/media/ucla/work/ntof_pass2/holistic2/yield/'; sys.path.insert(0,Y); sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17')
from endf6 import T
from ear2_beam import flux
t=T(Y+'xs/005_B_011.endf'); E,s=t.xs(102); print('11B(n,g) thermal',np.interp(25.3e-9,E,s),'mb'); 
for a,b in((5e-3,5e-2),(.2,.7),(.8,1.5),(1.5,3)): k=(E>a)&(E<b); g=np.geomspace(a,b,20000); y=np.interp(g,E,s); print(f'{a}-{b} MeV: peak {y.max():.3g} mb at {g[y.argmax()]:.4g}; area {np.trapezoid(y,g)*1e3:.3g} b eV')
n,e=flux.per_pulse(); RHO=2.52; NB=RHO*.25*.7826/10.811*6.022e23*1e-24; N10,N11=.199*NB,.801*NB; NC=RHO*.25*.2174/12.011*6.022e23*1e-24; print('atoms/b: 10B %.4f 11B %.4f C %.5f'%(N10,N11,NC))
tot=0;R=[]
for i in range(len(n)):
    lo,hi=max(e[i],1e-3),e[i+1]
    if hi<=lo or n[i]==0: continue
    g=np.geomspace(lo,hi,2001); c=np.sqrt(g[1:]*g[:-1]); w=np.diff(np.log(g)); w=w/w.sum(); sa=3840*np.sqrt(.0253/c); sg=np.interp(c*1e-6,E,s)*1e-3; sg=np.where(c<1e-1*E[0]*1e6,sg,sg)
    x=N10*sa; ab=(1-np.exp(-x))/x; k=(w*N11*sg*ab).sum()*n[i]; R.append((c.mean(),k)); tot+=k
R=np.array(R); print('total 12B from 11B(n,g) per pulse',tot.round(1)); b=[0,.5,1e2,1e4,1e5,1e6,1e8]; print([(b[i],b[i+1],R[(R[:,0]>=b[i])&(R[:,0]<b[i+1]),1].sum().round(2)) for i in range(6)])
print('C(n,p) in the disc, whole beam:',2.28e7*.98*NC*1e-3)
