"""var.py runs -- variants of the height fit for Al 5.9 keV and Mn 337 eV"""
import sys,numpy as np
from peakfit import *
runs=sys.argv[1:];q0=(19.4,19.7)
for p in P[:2]:
    def show(l,*a,**k):
        try: q,e,c2,nd,*_=fit(*a,starts=q0,**k);print(f'{p[0]} {l:26s} {q[0]:.3f} +- {e[0]:.3f}  A {q[1]:.3f}+-{e[1]:.3f} chi2 {c2:.0f}/{nd}',flush=True)
        except Exception as x: print(l,x)
    Y,TE=load(runs);show('all',Y,TE,p)
    for n in(.03,.1): show(f'sample {n} Al/at/b',Y,TE,p,ns=n if 'Al' in p[0] else n/200)
    show('t0 +50 ns',Y,TE,p,t0=.05);show('lambda < 1.2 m',Y,TE,p,tr=1.2)
    w=list(p);w[3]+=1.2 if 'Al' in p[0] else 5;w[4]-=1.5 if 'Al' in p[0] else 10;show('narrow window',Y,TE,w);w=list(p);w[6]=3;show('cubic base',Y,TE,w)
    Y,TE=load(runs,f=('WAL',));show('walls',Y,TE,p);Y,TE=load(runs,f=('PSS',));show('plastics',Y,TE,p);Y,TE=load(runs,6,13);show('amp > 10 mV',Y,TE,p)
