import sys
from peakfit import *
for rs in(['224355'],['224363'],['224367'],['224401'],['224355','224363','224367','224401']):
    Y,TE=load(rs,f=('PSS',))
    for p in P[:2]: q,e,c2,nd,*_=fit(Y,TE,p,starts=(19.6,19.75));print(rs,p[0],f'H {q[0]:.3f} +- {e[0]*max(1,(c2/nd)**.5):.3f} A {q[1]:.3f}+-{e[1]:.3f} chi2 {c2:.0f}/{nd}',flush=True)
