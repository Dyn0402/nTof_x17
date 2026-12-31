"""life.py -- the fit of ref4c/h4b.py with new constants, run weights, bars and pulse types. New values carry a hidden offset (hid.npy); only differences to the primary are printed until final.py."""
import os,sys; from const import *; import shape; from scipy.optimize import least_squares
if not os.path.exists('hid.npy'): np.save('hid.npy',np.random.default_rng().uniform(-3,3))
_HID=float(np.load('hid.npy')); HL='/media/ucla/work/ntof_pass2/holistic4/halflife/w/'
z=np.load(HL+'low.npz'); LL=z['L'].astype(float); EL,TL=z['EL'],z['TL']; zz=np.load(HL+'lowz.npz'); Zr=zz['Z'].sum(0)/zz['n'].sum()/.08; Zi8=zz['i8'].sum()/zz['n'].sum(); TOP=[2.6,2.6]+[2.3]*6
LB=np.stack([LL[:,i][:,EL[1:]<=TOP[i]+1e-6].sum(1) for i in range(8)],1); LB=LB.reshape(len(B.RUN),8,-1,2,2,2).sum(3)  # run,bar,t(1ms from 8),cls,ctl
W=B.W; W=W[W.beam&(W.q>.1)&W.run.isin(B.RUN)&(W.ps>1.7e9)]; _x={n:idx(W.ps.to_numpy(),TAU[n]) for n in('li','sh','al')}; _r=np.searchsorted(B.RUN,W.run); _c=(W.q>.86).astype(int).to_numpy()
XR={n:np.array([[v[(_r==r)&(_c==c)].mean() if ((_r==r)&(_c==c)).any() else 0 for c in(0,1)] for r in range(len(B.RUN))])*B.NB for n,v in _x.items()}   # sum over windows
def es_h(E): return B.H[:,:,B.es(*E)].sum(2)   # run,bar,t,cls,ctl
_H={}
def fr(E,bars): h=es_h(E)[:,bars][:,:,B.ts(40,60)][...,0].sum(); return h/es_h((3.3,7.5))[:,:,B.ts(40,60)][...,0].sum()
_d,_Hz,_la=zero(); _X=np.stack([np.ones(len(_d))]+[idx(_d.ps.to_numpy(),TAU[n]) for n in('li','sh','al')],1)
OFF=B.OFF[:,B.es(3.3,7.5)].sum(1)/B.TOFF
def consts(bars=range(8),Aal=False,main_sh=True,which='both'):
    """GLS of A8 and the short term of the main sample"""
    bars=list(bars); y=_Hz[:,bars][:,:,1].sum(1); p,C,_=reg(y,_X[:,:3]); s=[shape.fit(bars=bars,c0=OFF[bars].sum(),As=a) for a in(0.,.1)]; b0,k,e=s[0][0],(s[1][0]-s[0][0])/.1,s[0][1]
    F=np.linalg.inv(C); g=F@p; u=np.array([0,1.,-k]); 
    if which!='zero': F=F+np.outer(u,u)/e**2; g=g+u*b0/e**2
    if which=='shape': F=np.outer(u,u)/e**2+np.linalg.inv(C)*np.outer([1,1e-6,1],[1,1e-6,1]); g=F@np.array([p[0],b0+k*p[2],p[2]])
    C=np.linalg.inv(F); return C@g,C
def lowc(a8,bars=range(8),al=True):
    bars=list(bars); f=.309*len(bars)/8; y=_Hz[:,bars][:,:,0].sum(1); X=_X[:,[0,2,3] if al else [0,2]]*.08; o=f*a8*_X[:,1]*.08; p=np.array([1.7,.8,.02][:X.shape[1]])*len(bars)/8
    for _ in range(60): m=np.maximum(X@p+o,1e-3); C=np.linalg.inv((X/m[:,None]).T@X); p=C@(X.T@((y-o)/m))
    return p,C
def expo(T,tau): return tau*(np.exp(-T[:-1]/tau)-np.exp(-T[1:]/tau))
def fit(t=(20,79),E=(3.3,7.5),bars=range(8),cls=(0,1),w=None,sd=.15,a8=None,ea=None,con=None,old=False,kl=0.,ekl=.3,al=True,cosadd=0.,taufix=None,hide=True,dg=None,cl=None,d0=0.,ndraw=None):
    bars=list(bars); cls=list(cls); w=np.ones(len(B.RUN)) if w is None else w; S1=lambda a:np.tensordot(w,a,(0,0)); T=np.arange(t[0],t[1]+1.); tm=(T[1:]+T[:-1])/2; k=slice(int(t[0]-4),int(t[1]-4)); kk=slice(int(t[0]-8),int(t[1]-8))
    h=es_h(E) if E not in _H else _H[E]; _H[E]=h; h=S1(h[:,bars][:,:,k][:,:,:,cls].sum((1,3))); n0=h[:,0]; ac=h[:,1]; ac=np.maximum(np.poly1d(np.polyfit(tm,ac,2))(tm) if ac.sum()>50 else ac*0+ac.mean(),0)
    nb=S1(B.NB[:,cls].sum(1)); q=S1(B.QQ[:,cls].sum(1)); f8=fr(E,bars); l=S1(LB[:,bars][:,:,kk][:,:,:,cls].sum((1,3))); y,ya=l[:,0],l[:,1]; yn=y-ya; vy=y+ya; vn=np.maximum(n0,1); q8=.309*len(bars)/8/ (1 if E!=(3.3,7.5) else 1)
    XX={n:S1(v[:,cls].sum(1)) for n,v in XR.items()}; x8=(XX['li']+q*np.exp(-.045/1.21))*1e-3; xs=(XX['sh']+q)*1e-3; xa=(XX['al']+q)*1e-3; cosE=B.OFF[bars][:,B.es(*E)].sum()/B.TOFF
    if old: a8=11.3 if a8 is None else a8; ea=1.6 if ea is None else ea; x8=S1(B.I8*B.NB.sum(1))/S1(B.NB.sum(1))*nb*1e-3+q*np.exp(-.045/1.21)*1e-3; K0=cosE*nb*1e-3; eK=.01*K0; Lk=sum(Zr[i][EL[1:]<=TOP[i]+1e-6].sum() for i in bars); KL0=(Lk+kl)*nb*1e-3-q8*a8*Zi8*nb*1e-3; eL=.1*Lk*nb*1e-3; dL=-q8*Zi8*nb*1e-3; li9=.7*a8/11.3; dK=0
    else:
        p_,C_=consts(bars) if con is None else con; a8=p_[1] if a8 is None else a8; ea=C_[1,1]**.5 if ea is None else ea; fs=f8/fr((3.3,7.5),bars); K0=(cosE+cosadd)*nb*1e-3+p_[2]*fs*xs; eK=np.hypot(.01*cosE*nb*1e-3,fs*xs*(C_[2,2]*(1-C_[1,2]**2/C_[1,1]/C_[2,2]))**.5); dK=fs*xs*C_[1,2]/C_[1,1]
        if cl is None: cl=lowc(a8,bars,al)
        p2=cl[0]; KL0=(p2[0]*nb*1e-3+p2[1]*xs+(p2[2]*xa if al else 0))+kl*nb*1e-3; eL=ekl*nb*1e-3; dL=0.; li9=.7*a8/11.3
    f8n=f8/(fr((3.3,7.5),bars)); f8=f8n*(1 if not old else f8/f8n); n=n0-ac-li9*x8*f8*.9*expo(T,257.2); eps=1. if dg is None else dg(tm); n=n/eps; vn=vn/eps**2
    KL=lambda p3,p4:KL0+dL*p3*ea+p4*eL+q8*(a8+p3*ea)*x8; S=n[tm>45].sum()/expo(T,29.)[tm>45].sum(); late=tm>45; q8r=(yn-KL(0,0))[late].sum()/(n-K0-a8*x8*f8)[late].sum()
    def f(p):
        e=p[0]*S*expo(T,p[1]); KM=K0+p[5]*eK+p[3]*ea*dK+(a8+p[3]*ea)*x8*f8; r=(tm/20)**p[6]; c=p[2]*r; l=yn-KL(p[3],p[4]); m=e+KM+p[2]*l+p[2]*(r-1)*(l-q8r*p[7]*S*expo(T,p[1])); return np.r_[(n-m)/np.sqrt(vn+c**2*vy),p[3],p[4],p[5],(p[6]-d0)/sd,(p[7]-1)/.3]
    o=least_squares(f,[.8,29.3,.8,0,0,0,d0,1.],x_scale=[1,1,1,1,1,1,.1,1]); C=np.linalg.inv(o.jac.T@o.jac); nn=len(n); return dict(tau=o.x[1]+(_HID if hide and not old else 0),err=C[1,1]**.5,chi2=(o.fun[:nn]**2).sum(),ndf=nn-4,R=o.x[2],d=o.x[6],a8=a8+o.x[3]*ea,ea=ea,const=dict(cos=cosE,K0=K0/nb*1e3,x8=x8/nb*1e3,xs=xs/nb*1e3,KL0=KL0/nb*1e3,p4=o.x[4]),pull=o.x[3:])
if __name__=='__main__':
    o=fit(old=True); print('closure on the adopted fit (29.22): %.3f+-%.3f chi2 %.0f/%d'%(o['tau'],o['err'],o['chi2'],o['ndf']),o['const'])
    p,C=consts(); print('main cos,A8,short',p.round(3),np.sqrt(np.diag(C)).round(3)); q,Cq=lowc(p[1]); print('pairs cos,short,28Al',q.round(3),np.sqrt(np.diag(Cq)).round(3))
    o=fit(); print('primary err %.3f chi2 %.0f/%d R %.3f d %.2f'%(o['err'],o['chi2'],o['ndf'],o['R'],o['d']),{k:round(float(v),2) for k,v in o['const'].items()},o['pull'].round(2))
