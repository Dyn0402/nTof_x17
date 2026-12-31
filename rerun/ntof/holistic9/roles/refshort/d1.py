"""d1.py -- upper limit (95 %, one sided) on the early hard pulses (3-7 MeV, 1-20 ms) from aluminium, with every place free"""
from c1 import *
C=pd.read_csv('../../holistic5/chain/cap1_vol.csv'); C=C[C.Z==13]; allv=sum(PL.values(),[]); nK=len(K)
def lim(t,nw=.03,nb=.025,ne=.15,nc=.15,use='wby',mx=12.,d=2.71,scale=True,lab='',far=None):
    h=np.array([C[(C.target==t)&C.name.isin(PL[k])].hard.sum() if k!='al_far' else C[(C.target==t)&~C.name.isin(allv)].hard.sum() for k in K]); sel=np.r_[tuple(np.r_[s] for s,c in((iw,'w'),(ib,'b'),(iy,'y')) if c in use)]
    def chi(p):
        a=p[:nK]; m=((A0+D['w']*p[nK]+D['b']*p[nK+1])@a)*(1+p[nK+3]); m=m.copy(); m[ib]*=1+p[nK+2]; v=(V0**2)@(a**2); return (((y-m)**2/(e**2+(.04*y)**2+v))[sel]).sum()+(p[nK]/nw)**2+(p[nK+1]/nb)**2+(p[nK+2]/max(ne,1e-3))**2+(p[nK+3]/max(nc,1e-3))**2
    B=[(0,mx)]*nK+[(-.15,.15)]*2+[(-.5,.5)]*2
    best=None
    for s in range(6):
        r=minimize(chi,np.r_[np.random.default_rng(s).uniform(.2,2,nK),0,0,0,0],bounds=B,method='L-BFGS-B',options=dict(maxiter=3000,maxfun=60000))
        if best is None or r.fun<best.fun: best=r
    ndf=len(sel)-nK; S=max(1.,best.fun/ndf) if scale else 1.; top=0
    for s in range(6):
        x0=best.x+np.r_[np.random.default_rng(50+s).normal(0,.15,nK),np.zeros(4)]; x0[:nK]=np.clip(x0[:nK],.01,mx)
        r=minimize(lambda p:-(p[:nK]@h)/h.sum(),x0,bounds=B,constraints=[dict(type='ineq',fun=lambda p:best.fun+S*d-chi(p))],method='SLSQP',options=dict(maxiter=600))
        if best.fun+S*d-chi(r.x)>-.02 and -r.fun>top: top=-r.fun; xx=r.x
    print(f'{t:5s} {lab:46s} chi2 {best.fun:5.1f}/{ndf} best {best.x[:nK]@h/h.sum():.2f} | 95 % limit {top:.2f} x Geant4 ({top*h.sum():.0f} of {h.sum():.0f}) at',dict(zip([k[3:] for k in K],xx[:nK].round(1))),'nuis',xx[nK:].round(2),flush=True); return top
lim('3He',lab='default: rel. 15 %, common 15 %'); lim('3He',ne=0,lab='no relative error (as short9)'); lim('3He',ne=.3,lab='relative 30 %'); lim('3He',ne=.15,nc=.2,lab='common 20 %'); lim('3He',use='wb',lab='without height'); lim('3He',use='b',lab='bars only'); lim('3He',mx=3.,lab='factors 0-3'); lim('3He',nw=.06,nb=.05,lab='wider scales'); lim('B4C',lab='default'); lim('none',lab='default')
h=np.array([C[(C.target=='3He')&C.name.isin(PL[k])].hard.sum() if k!='al_far' else C[(C.target=='3He')&~C.name.isin(allv)].hard.sum() for k in K]); print('hard per bar 28Al pulse by place',dict(zip(K,(h/A0[ib][2:6].sum(0)).round(2))),'hard',dict(zip(K,h.round(0))))
