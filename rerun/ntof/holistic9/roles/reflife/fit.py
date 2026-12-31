"""fit.py -- (3) own fit. M(t)=A e(t)+K_M+C(t)*R*(t/20)^d ; L(t)=rho*A e(t)+K_L+C(t), C free in each ms bin (profiled analytically), 9Li small. Priors: 8Li, KL non-8Li part, cosmics, d. Values printed with hidden offset."""
from com import *; import os,sys; from scipy.optimize import least_squares
if not os.path.exists('hid.npy'): np.save('hid.npy',np.random.default_rng().uniform(-2,2))
HID=float(np.load('hid.npy')); G=np.array([2.07,1.89,1.85,1.67,1.99,1.68,1.94,1.72]); LCFG=dict(k5=5.3,ek5=.4,a8=10.2,ea=1.3,tie=.309,etie=.08,ec=.15,sd=.15)
def expo(a,b,tau): return tau*(np.exp(-a/tau)-np.exp(-b/tau))
def fit(lo=20,hi=79,sel=None,bars=None,d0=0.,M=None,L=None,cadd=0.,li9=.7,kfree=False,**kw):
    c=dict(LCFG,**kw); s=np.ones(len(W),bool) if sel is None else sel; f=1 if bars is None else len(bars)/8; nk=s.sum()*1e-3; xb=(W.x8+W.q*np.exp(-.045/tau8)).to_numpy()[s].mean(); a=np.arange(lo,hi); b=a+1.; t=a+.5
    m,ma=hist(s,1,bars,lo,hi) if M is None else M; l,la=hist(s,0,bars,lo,hi) if L is None else L; m=m-np.poly1d(np.polyfit(t,ma,1))(t); l=l-np.poly1d(np.polyfit(t,la,1))(t); vm=np.maximum(m,1); vl=np.maximum(l+2*la,1); cos=COS.sum() if bars is None else COS[bars].sum()
    S=m[t>45].sum()/expo(a,b,29.)[t>45].sum()
    def f_(p):   # tau,A,rho,R,d,a8,k5,cos,tie
        tau,A,rho,R,d,a8,k5,co,tie=p; e=A*S*expo(a,b,tau); r=R*(t/20)**d; km=(co+a8*xb*f)*nk; kl=(k5*f+tie*f*a8*xb)*nk; dm=m-e-km-li9*a8/11.3*xb*f*nk*.9*np.exp(-t/257.2); dl=l-rho*e-kl; v=vm+r**2*vl
        return np.r_[(dm-r*dl)/np.sqrt(v),(rho-.28)/c.get('erho',.04),(d-d0)/c['sd'],(a8-c['a8'])/c['ea'],0 if kfree else (k5-c['k5'])/c['ek5'],(co-cos-cadd)/c['ec'],(tie-c['tie'])/c['etie']]
    o=least_squares(f_,[29.3,.9,.28,.8,d0,c['a8'],c['k5'],cos+cadd,c['tie']],x_scale=[1,.1,.05,.1,.1,1,1,.1,.05]); C=np.linalg.inv(o.jac.T@o.jac); n=len(t); return dict(tau=o.x[0],hl=o.x[0]*ln2,e=C[0,0]**.5*ln2,p=o.x,C=C,chi2=(o.fun[:n]**2).sum(),ndf=n-5)
if __name__=='__main__':
    P=fit(); r0=P['hl']; print('primary (hidden) %.2f err %.2f chi2 %.0f/%d'%(r0+HID,P['e'],P['chi2'],P['ndf']),'pars',P['p'][1:].round(3))
    s0=fit(li9=0.); print('9Li off %+.3f'%(s0['hl']-r0))
    def s(l,**k): o=fit(**k); print(f"{l:30s} {o['hl']-r0:+.3f} err {o['e']:.2f} chi2 {o['chi2']:.0f}/{o['ndf']} d {o['p'][4]:+.2f} k5 {o['p'][6]:.2f} a8 {o['p'][5]:.1f}",flush=True)
    for x in(16,18,22,25,28,32): s(f'from {x}',lo=x)
    s('to 65',hi=65)
    for x in(-1.3,1.3): s(f'a8 {x:+}',a8=10.2+x,ea=1e-3)
    for x in(3.5,4.9,5.7): s(f'k5 {x}',k5=x,ek5=1e-3)
    s('k5 free',kfree=True)
    for x in(0,.15,-.15): s(f'd={x}',d0=x,sd=1e-3)
    s('d free',sd=2.); s('cos +.5 %',cadd=.074,ec=1e-3); s('tie .2',tie=.2,etie=1e-3); s('all fixed d=0',a8=10.2,ea=1e-3,ek5=1e-3,sd=1e-3,ec=1e-3,etie=1e-3)
    for i in range(4): s('arm '+'ABCD'[i],bars=[2*i,2*i+1])
    for c in(0,1): s(('parasitic','dedicated')[c],sel=(W.cl==c).to_numpy())
    h=W.run.to_numpy()%2==0; s('even',sel=h); s('odd',sel=~h)
    h=(W.x8>.12).to_numpy(); s('8Li history high',sel=h); s('8Li history low',sel=~h)
