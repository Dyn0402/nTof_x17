"""final1d.py -- time-only fit of 12B with the 8Li constant per arm, 9Li of the present pulse included; arms, start times, tail shapes; fit in energy and time per arm-common constants -> final1d.csv"""
from et import *; import et
AR=dict(A=(4.10,.70),B=(2.04,.60),C=(3.08,.62),D=(2.02,.64)); R=[]   # Hz per nominal pulse at zero time, 3.3-7.5 MeV, regression on earlier pulses (ref_life)
def f1(lab,a8,ea,bars=range(8),t=(20,79),li9=.7,n_pri=(4,.5),tail='power',ex=0.):
    d=data(t=t,bars=bars); cos=OG[list(bars)][:,es(3.3,7.5)].sum()/TOFF*d['nb']*1e-3; n=d['n']-li9*a8/11.3*d['x8']*.9*expo(d['T'],257.2); o=fit(n,None,d['T'],cos+a8*d['x8'],ec=np.hypot(ea*d['x8'],cos*.01),extra=d['acc'],tail=tail,n_pri=n_pri); R.append(dict(what=lab,tau=o['tau'],err=o['err'],n=o['n'],chi2=o['chi2'],ndf=o['ndf'])); print(f"{lab:40s} {o['tau']:.2f}+-{o['err']:.2f} n {o['n']:.2f} chi2 {o['chi2']:.0f}/{o['ndf']}"); return o['tau'],o['err']
f1('all arms',11.3,1.6); [f1(f'9Li {v} Hz',11.3,1.6,li9=v) for v in(0.,1.3)]; f1('Maxwell tail',11.3,1.6,tail='maxw')
for t in(18,22,25,28,32): f1(f'from {t} ms',11.3,1.6,t=(t,79))
for nm,q in(('own 8Li',AR),('common 8Li',{a:(2.82,.4) for a in 'ABCD'})):
    r=np.array([f1(f'arm {a}, {nm}',*q[a],bars=(2*i,2*i+1)) for i,a in enumerate('ABCD')]); w=r[:,1]**-2; m=(r[:,0]*w).sum()/w.sum(); print(nm,f'mean {m:.2f}+-{w.sum()**-.5:.2f} chi2 {(((r[:,0]-m)/r[:,1])**2).sum():.1f}/3')
pd.DataFrame(R).to_csv('final1d.csv',index=False)
