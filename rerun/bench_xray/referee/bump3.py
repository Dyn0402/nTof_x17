"""bump3.py -- C2: how much the bump depends on the start of the range and on the background shape (exp / exp+flat); low voltage, muon points, 1000 toys, sim-scale and argon-scale line template and free Gaussian"""
import bump_test as b, bump2 as c; from refcommon import *
d=pool(); d=d[d.good&d.mu&d.S.str.startswith('low')]
for lo in(.55,.65,.75,.85):
    e=np.arange(lo,2.1501,.05); x=(e[1:]+e[:-1])/2
    b.x2=c.x2=x; c.GA=[b.n01(np.exp(-.5*((x-m)/s)**2)) for m,s in b.GR]; c.T=b.n01(b.lines(['Cr K','Fe K','Ni K','Cu K'],.455/2.96,x)); c.T2=b.n01(b.lines(['Cr K','Fe K','Ni K','Cu K'],1/5.71,x)); o=c.one(('start %.2f'%lo,np.histogram(d.mb,e)[0].astype(float))); print({k:round(v,3) if not isinstance(v,str) else v for k,v in o.items()})
m=d.mb; h,w=((m>.8)&(m<1.1)).sum(),((m>1.1)&(m<1.6)).sum(); print('N .8-1.1',h,'1.1-1.6',w)
k=b.K; S=b.S[['Cr K','Fe K','Ni K','Cu K']].sum(axis=1); xx=np.arange(.8,1.6,.01)
for n,s in(('argon scale',.455/2.96),('sim scale',1/5.71)): y=b.lines(['Cr K','Fe K','Ni K','Cu K'],s,xx); print(n,'expected share in 1.1-1.6 of 0.8-1.6',round(y[xx>=1.1].sum()/y.sum(),2))
