"""d2.py -- d1 repaired: MC variance frozen at the best fit (in d1 large factors with a low efficiency inflated the error), b = factor x (1 + common) so the problem is convex for a given common term"""
import io,contextlib
from c1 import *
C=pd.read_csv('../../holistic5/chain/cap1_vol.csv'); C=C[C.Z==13]; allv=sum(PL.values(),[]); nK=len(K)
hard=lambda t:np.array([C[(C.target==t)&C.name.isin(PL[k])].hard.sum() if k!='al_far' else C[(C.target==t)&~C.name.isin(allv)].hard.sum() for k in K])
def lim(t,nw=.03,nb=.025,ne=.15,nc=.15,use='wby',mx=12.,d=2.71,lab='',data=None):
    h=hard(t); yy=y if data is None else data; sel=np.r_[tuple(np.r_[s] for s,c in((iw,'w'),(ib,'b'),(iy,'y')) if c in use)]; ne=max(ne,1e-3); v=(V0**2)@np.ones(nK)
    for it in range(3):
        ee=np.sqrt(e**2+(.04*yy)**2+v)
        def R(p): m=(A0+D['w']*p[nK]+D['b']*p[nK+1])@p[:nK]; m=m.copy(); m[ib]*=1+p[nK+2]; return np.r_[((yy-m)/ee)[sel],p[nK]/nw,p[nK+1]/nb,p[nK+2]/ne]
        r=least_squares(R,np.r_[np.ones(nK),0,0,0],bounds=(np.r_[np.zeros(nK),[-.15]*2,-.6],np.r_[np.full(nK,mx),[.15]*2,.8])); v=(V0**2)@(r.x[:nK]**2)
    c0=2*r.cost; ndf=max(len(sel)-int((r.x[:nK]>.01).sum()),1); S=max(1.,c0/ndf); top=0
    for c in np.linspace(-1.6*nc,0,9):
        room=S*d-(c/nc)**2
        if room<=0: continue
        for s in range(3):
            x0=r.x+np.r_[np.random.default_rng(s).uniform(0,.4,nK),0,0,0]
            q=minimize(lambda p:-(p[:nK]@h)/h.sum(),x0,bounds=[(0,mx)]*nK+[(-.15,.15)]*2+[(-.6,.8)],constraints=[dict(type='ineq',fun=lambda p:c0+room-(R(p)**2).sum())],method='SLSQP',options=dict(maxiter=500))
            if c0+room-(R(q.x)**2).sum()>-.02 and -q.fun/(1+c)>top: top=-q.fun/(1+c); xx=q.x; cc=c
    if lab: print(f'{t:5s} {lab:44s} chi2 {c0:5.1f}/{ndf} best {r.x[:nK]@h/h.sum():.2f} | 95 % limit {top:.2f} x Geant4 ({top*h.sum():.0f} of {h.sum():.0f}) at',{k[3:]:float(round(a/(1+cc),1)) for k,a in zip(K,xx)},'w b rel common',[float(round(q,2)) for q in (*xx[nK:],cc)],flush=True)
    return top
if __name__=='__main__':
    for t,l,kw in (('3He','default: relative 15 %, common 15 %',{}),('3He','no relative error (as short9)',dict(ne=0)),('3He','relative 30 %',dict(ne=.3)),('3He','common 20 %',dict(nc=.2)),('3He','relative 30, common 20, scales 6 and 5 %',dict(ne=.3,nc=.2,nw=.06,nb=.05)),('3He','without height',dict(use='wb')),('3He','bars only',dict(use='b')),('3He','factors 0-3',dict(mx=3.)),('3He','no common error (cancels with hard pulses)',dict(nc=1e-3)),('B4C','default',{}),('B4C','worst',dict(ne=.3,nc=.2,nw=.06,nb=.05)),('none','default',{}),('none','worst',dict(ne=.3,nc=.2,nw=.06,nb=.05))): lim(t,lab=l,**kw)
