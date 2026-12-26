"""gvar.py -- how much the extra-loss factor g depends on the choices of final.py: fit window, step or fade, and half of the data"""
import final; from final import *; X0={h:table(d if h=='all' else d[(d.si%2==1)==(h=='odd')],ED) for h in ('all','even','odd')}
for h,X in X0.items():
    for a in 'AC':
        x=X[X.probe==a]; l=x[x.lo>=30]; L=l.H.sum()/l.N.sum(); p=x[x.ded==0].set_index('lo')
        for w in ((3,9),(3,11),(4,11),(5,12),(3,6),(6,9),(9,11),(11,14)):
            m=p[(p.index>=w[0])&(p.index<w[1])]; A=np.array([acc(a,'par',lo,lo+1) for lo in m.index]); y,e=m.eff/L/A,m.err/L/A; print(h,a,w,'%.3f +- %.3f'%((y/e**2).sum()/(1/e**2).sum(),(1/e**2).sum()**-.5))
