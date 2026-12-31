"""more.py -- toys for the counting error, C1 corrected above 8 MeV, effect of the C1 faults on the adopted range."""
import re,sys; s=open('life.py').read().split("if __name__=='__main__'")[0]
s=s.replace("    def f(p):\n","    if toy is not None: n,yn=toy(n,yn,vn,vy)\n    def f(p):\n",1).replace("ndraw=None","toy=None").replace("pull=o.x[3:])","pull=o.x[3:],m=n-o.fun[:nn]*np.sqrt(vn+(o.x[2]*(tm/20)**o.x[6])**2*vy),n=n,yn=yn,jac=o)")
exec(s); con=consts(); cl=lowc(con[0][1]); P=fit(con=con,cl=cl); fx=dict(ea=1e-3,ekl=1e-3,sd=1e-3); G=fit(con=con,cl=cl,**fx); rng=np.random.default_rng(3)
R=G['R']; V=[]
for i in range(300):
    def toy(n,yn,vn,vy): y=yn+rng.normal(0,vy**.5); return G['m']+rng.normal(0,vn**.5),y
    q=fit(con=con,cl=cl,toy=toy,**fx); V.append((q['tau']-G['tau'],q['err'],q['chi2']))
V=np.array(V); print('toys priors fixed: mean %.3f rms %.3f formal %.3f chi2 %.0f'%(V[:,0].mean(),V[:,0].std(),V[:,1].mean(),V[:,2].mean()))
import c1fit as F,bars
g=F.go(4,'ga'); a=g[0][7]; print('C1 g,a',g[0][6:],'beta',g[4].round(2)); tm=np.arange(20,79)+.5; hh=np.exp(-(tm-20)/30); hh-=hh[-1]
for E in((8.,13.),(9.,13.),(7.5,9.5)):
    h=B.H[:,4][:,:,B.ts(25,60)][...,0].sum((0,2,3)); cum=np.r_[0,np.cumsum(h)]; f_=lambda e:np.interp(e,B.EB,cum); q=lambda x:f_(min(E[1]/x,60))-f_(E[0]/x); be=np.log(q(1.02)/q(.98))/.04
    e=F.Ei[F.ii==4]; off=[(lambda e:((e>=E[0])&(e<E[1])).sum())(F.E_of(2,0,F.mV_of(2,0,e)*x)) for x in(1.,g[0][6])]; cs=np.ones(8); cs[4]=off[1]/off[0]
    D=B.data(E=E,t=(20,79),bars=[4],cosscale=cs); n=(D['n']-D['acc']); K=D['cos']+10*D['x8']*h4_ if 0 else D['cos']; nc=K+(n-K)/(1+be*a*hh)
    o0=bars.fit([4],E); o1=bars.fit([4],E,cs=cs); o2=bars.fit([4],E,cs=cs,h=nc); 
    dA=B.data(E=E,t=(20,79)); tot=dA['n']-dA['acc']-n+nc; oa=bars.fit(list(range(8)),E); ob=bars.fit(list(range(8)),E,cs=cs,h=tot); oc=bars.fit([0,1,2,3,5,6,7],E)
    print(E,'beta %.1f cosmic factor %.2f'%(be,cs[4]),'C1 as is %.2f+-%.2f chi2 %.0f | cosmics %.2f chi2 %.0f | +gain %.2f+-%.2f chi2 %.0f/57'%(*o0[:2],o0[4],o1[0],o1[4],*o2[:2],o2[4]),'| all %.2f+-%.2f -> %.2f chi2 %.0f->%.0f, no C1 %.2f'%(oa[0],oa[1],ob[0],oa[4],ob[4],oc[0]))
# adopted range
E=(3.3,7.5); h=B.H[:,4][:,:,B.ts(25,60)][...,0].sum((0,2,3)); cum=np.r_[0,np.cumsum(h)]; f_=lambda e:np.interp(e,B.EB,cum); q=lambda x:f_(E[1]/x)-f_(E[0]/x); be=np.log(q(1.02)/q(.98))/.04; sh=B.H[:,4][:,B.es(*E)][:,:,B.ts(25,60)][...,0].sum()/B.H[:,:,B.es(*E)][:,:,:,B.ts(25,60)][...,0].sum()
hf=lambda x:np.exp(-(x-20)/30)-np.exp(-(78.5-20)/30); print('adopted range: C1 beta %.2f share %.3f'%(be,sh)); 
for l,k in(('C1 gain drift',dict(dg=lambda x:1+be*a*sh*hf(x))),('C1 cosmics gain 1.115 (beam-run windows: -.16 Hz)',dict(cosadd=-.16)),('all bars -.3 % drift',dict(dg=lambda x:1+be*-.003/.75*hf(x)))): 
    o=fit(con=con,cl=cl,**k); print(l,'%+.3f'%(o['tau']-P['tau']))
    o=fit(old=True,**{x:y for x,y in k.items() if x=='dg'}); print('   on the adopted fit %+.3f'%(o['tau']-fit(old=True)['tau']))
