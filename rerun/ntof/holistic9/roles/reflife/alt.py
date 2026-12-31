"""alt.py -- (3) methods without the low-energy template; same hidden offset, differences to the primary of fit.py"""
from fit import *; import fit as F; ev=__import__('importlib').import_module
P=F.fit(); r0=P['hl']; nk=len(W)*1e-3; xb=(W.x8+W.q*np.exp(-.045/tau8)).mean()
for lo in(12,13,14): o=F.fit(lo=lo); print('template from',lo,'%+.3f err %.2f chi2 %.0f/%d d %+.3f+-%.3f'%(o['hl']-r0,o['e'],o['chi2'],o['ndf'],o['p'][4],o['C'][4,4]**.5)); o=F.fit(lo=lo,sd=5.); print('   d free %+.3f err %.2f d %+.3f+-%.3f'%(o['hl']-r0,o['e'],o['p'][4],o['C'][4,4]**.5))
def tail(lo,n,en,a8=10.2,ea=1.3,h=None,K=None,f8=1.,nocap=False,hi=79):
    m,ma=hist(None,1,None,lo,hi) if h is None else h; a=np.arange(lo,hi); t=a+.5; m=m-ma; K0=COS.sum() if K is None else K; S=m.sum()/expo(a,a+1.,29.).sum(); q=lambda p:p[0]*S*expo(a,a+1.,p[1])+(K0+f8*p[3]*xb+p[5]*.01*K0)*nk+(0 if nocap else p[2]*nk*(t/30)**-p[4])
    f=lambda p:np.r_[(m-q(p))/np.sqrt(np.maximum(m,1)),(p[3]-a8)/ea,(p[4]-n)/en,p[5],p[2]*1e-3 if nocap else 0]
    o=least_squares(f,[.9,29.3,20.,a8,n,0],x_scale=[1,1,10,1,1,1]); C=np.linalg.inv(o.jac.T@o.jac); return o.x[1]*ln2-r0,C[1,1]**.5*ln2,(o.fun[:len(t)]**2).sum(),len(t)-3,o.x[2],o.x[4]
for lo in(20,25,30,35,40):
    for n,en in((4.7,.4),(3.5,.01),(6.,.01)): print('t^-n from',lo,'n',n,'%+.3f err %.2f chi2 %.0f/%d c %.0f n %.2f'%tail(lo,n,en))
for lo in(30,35,40,45): print('pure from',lo,'%+.3f err %.2f chi2 %.0f/%d'%tail(lo,4.7,.01,nocap=True)[:4])
# above 8 MeV: captures end at 7.7 (Al). cosmics scaled for C1, without C1
for E in((8.,13.),(8.5,13.),(9.,13.)):
  for lab,bars,sc in(('all bars, no correction',range(8),{}),('all, C1 cosmics x1.34 (life9)',range(8),{4:1.34}),('without C1',[0,1,2,3,5,6,7],{})):
    for lo in(16,20,25):
        cs=np.ones(8); 
        for k_,v in sc.items(): cs[k_]=v
        D=B.data(E=E,t=(lo,79),bars=list(bars),cosscale=cs); e=B.H[:,list(bars)][:,:,:,B.ts(40,60)][...,0].sum((0,1,3,4)); f8=e[B.es(*E)].sum()/B.H[...,0][:,:,:,B.ts(40,60)].sum((0,1,3,4))[B.es(3.3,7.5)].sum(); K=D['cos']/D['nb']*1e3; scale=len(W)/D['nb']; r=tail(lo,4.7,.01,h=(D['n']*scale,D['acc']*scale),K=K,f8=f8,nocap=True); print(E,lab,'from',lo,'%+.3f err %.2f chi2 %.0f/%d'%r[:4],'cos %.2f Hz f8 %.3f'%(K,f8))
