"""t2.py -- time-only fits with own choices of constant, tail, arms, and the high-energy sample -> t2.csv"""
from t1 import *; import t1,et
from et import OG,offg
import pandas as pd; R=[]
class X: pass
def fit1(lab,a8,ea,E=(3.3,7.5),t=(20,79),bars=range(8),gain=True,li9=0.,tail='power',g=None,**k):
    d=data(E=E,t=t,bars=bars); cos=(OG if gain else OFF)[list(bars)][:,es(*E)].sum()/TOFF*d['nb']*1e-3; n=d['n']-(li9*d['x8']*.9*expo(d['T'],257.2) if li9 else 0)
    ec=np.hypot(ea*d['x8'],cos*.01); o=fit(n,None,d['T'],cos+a8*d['x8'],ec=ec,extra=d['acc'],tail=tail,**k); R.append(dict(what=lab,tau=o['tau'],err=o['err'],n=o['n'],chi2=o['chi2'],ndf=o['ndf'],A8=(o['c']-cos)/d['x8'])); print(f"{lab:44s} {o['tau']:.3f}+-{o['err']:.3f} n {o['n']:.2f} A8 {(o['c']-cos)/d['x8']:.2f} chi2 {o['chi2']:.0f}/{o['ndf']}",flush=True); return o
if __name__=='__main__':
    fit1('A8 11.3+-1.3',11.3,1.3); fit1('A8 11.3+-1.6 (with 16N model)',11.3,1.6); fit1('the same, maxwell',11.3,1.6,tail='maxw'); fit1('+9Li 0.7',11.3,1.6,li9=.7); fit1('+9Li 1.5',11.3,1.6,li9=1.5); fit1('A8 fixed',11.3,.01); 
    for t in(20,25,30): fit1(f'from {t}, prior n 4.24+-.1',11.3,1.6,t=(t,79),n_pri=(4.24,.1)); fit1(f'from {t}, A8 fixed',11.3,.01,t=(t,79))
    AR=dict(A=(4.10,.70),B=(2.04,.6),C=(3.08,.62),D=(2.02,.64)); q=[]
    for i,a in enumerate('ABCD'): fit1(f'arm {a}, A8 = 2.82',2.82,.001,bars=(2*i,2*i+1)); o=fit1(f'arm {a}, own A8 {AR[a]}',*AR[a],bars=(2*i,2*i+1)); q.append((o['tau'],o['err']))
    q=np.array(q); w=1/q[:,1]**2; m=(q[:,0]*w).sum()/w.sum(); print('arms with own A8: mean',m,w.sum()**-.5,'chi2',(((q[:,0]-m)/q[:,1])**2).sum())
    for E in((8.5,13),):
        for t in(10,12,15,20):
            for nm,a in(('',.18),):
                for G in(OG,offg(1.),offg(-1.)):
                    d=data(E=E,t=(t,79)); cos=G[:,es(*E)].sum()/TOFF*d['nb']*1e-3; from scipy.optimize import least_squares
                    T=d['T']; f=lambda p:(d['n']-p[0]*1e3*expo(T,p[1])-cos*np.diff(T)*p[2]-a*4*d['x8'])/np.sqrt(d['n']); f2=lambda p:np.r_[f(p),(p[2]-1)/.01]; o=least_squares(f2,[1,29,1]); C=np.linalg.inv(o.jac.T@o.jac); print(f'{E} from {t}: tau {o.x[1]:.2f}+-{C[1,1]**.5:.2f} cos {o.x[2]:.3f} chi2 {2*o.cost:.0f}/{len(T)-3}')
    pd.DataFrame(R).to_csv('t2.csv',index=False)
