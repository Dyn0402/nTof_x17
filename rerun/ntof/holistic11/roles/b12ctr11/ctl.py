"""ctl.py -- controls: late (42-79 ms) P(wall), own-wall share of 3-7 MeV tags, partners per 100, mean life by class"""
from lib11 import *; from scipy.optimize import minimize
D,Q,nb,_=load(SETS['prod']); C,Lc=cosm(); print('prod Q %.0f bunches %d; cosmic live %.0f s'%(Q,nb,Lc))
L=D[(D.t>42)&(D.t<79)]; f=nb*.037/Lc
def part(x):
    s=0
    for c in('pop','pn0','pn1'): s+=(x[c]>.5).sum()-(x[c+'x']>.5).sum()
    for c in('wop','wn0','wn1'): s+=(x[c]>.3).sum()-(x[c+'x']>.3).sum()
    return s
for lo,hi in((3,9),(3,7),(3,5),(5,8),(8,13)):
    a=L[(L.E>lo)&(L.E<hi)]; c=C[(C.E>lo)&(C.E<hi)]; N=len(a)-f*len(c); W=(a.gE>WT).sum()-(a.gEx>WT).sum()-f*((c.gE>WT).sum()); W1=((a.gE>WT)|(a.g1>6)).sum()-((a.gEx>WT)|(a.g1x>6)).sum()-f*((c.gE>WT)|(c.g1>6)).sum(); pp=part(a)-f*part(c)
    print(f'{lo}-{hi}: N {len(a)} cosmic {f*len(c):.0f} ({100*f*len(c)/len(a):.1f} %)  P(own wall) {W/N:.4f} +- {(W/N*(1-W/N)/N)**.5:.4f}  with single ends {W1/N:.4f} accidental {(a.gEx>WT).mean():.5f} {(a.g1x>6).mean():.4f}; partners per 100 {100*pp/N:.2f} +- {100*(part(a)**.5)/N:.2f}; cosmic P {(c.gE>WT).mean():.3f}')
def tau(x,cz,lo,e=None):
    e=np.linspace(lo,79,16); h=np.histogram(x,e)[0]; c=cz*np.diff(e)*1e-3*nb
    g=lambda p:p[0]*(np.exp(-(e[:-1]-lo)/p[1])-np.exp(-(e[1:]-lo)/p[1]))+c; q=lambda p:(g(p)-h*np.log(np.maximum(g(p),1e-9))).sum() if p[1]>1 and p[0]>0 else 1e12
    s=minimize(q,[h.sum()*1.5,29.],method='Nelder-Mead',options=dict(maxiter=9999,xatol=1e-4,fatol=1e-4)); T=s.x[1]; d=1e-2*T; pr=lambda t:minimize(lambda a:q([a[0],t]),[s.x[0]],method='Nelder-Mead',options=dict(xatol=1e-4,fatol=1e-4)).fun; k=(pr(T+d)+pr(T-d)-2*s.fun)/d**2; m=g(s.x); return T,k**-.5,((h-m)**2/m).sum(),len(h)-2
for lo,hi in((3,9),(3,5),(5,8),(8,13)):
    for nm,w in(('no wall',0),('wall',1)):
        for t0 in(36,42,48):
            s=lambda d:d[(d.E>lo)&(d.E<hi)&((d.gE>WT)==bool(w))]; x=s(D); print(f'{lo}-{hi} {nm:8} from {t0}: mean life %.2f +- %.2f chi2 %.0f/%d'%tau(x.t[x.t>t0],len(s(C))/Lc,t0))
