"""h4b.py -- (h4a.py with the mixture change d acting on the captures only) own half-life fit without a tail model: M(t) - R (t/20)^d L(t) = A exp(-t/tau) + const, M = triggers 3.3-7.5 MeV, L = pairs of 1.0-2.3(2.6) MeV; captures cancel for the right R, whatever their time shape and whatever the 12B share of L. Constants measured (windows without protons, cosmics, 8Li). Also: fit from late times with no capture term; high-energy sample."""
import sys,os,numpy as np,warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic4/halflife/r2'); H='/media/ucla/work/ntof_pass2/holistic4/halflife/'; cw=os.getcwd(); os.chdir(H+'r2'); import base as B; os.chdir(cw)
from scipy.optimize import least_squares
z=np.load(H+'w/low.npz'); LL=z['L'].astype(float); EL=z['EL']; TL=z['TL']; zz=np.load(H+'w/lowz.npz'); Zr=zz['Z'].sum(0)/zz['n'].sum()/.08; Zi8=zz['i8'].sum()/zz['n'].sum()
TOP=[2.6,2.6]+[2.3]*6; ln2=np.log(2)
def expo(T,tau): return tau*(np.exp(-T[:-1]/tau)-np.exp(-T[1:]/tau))
def cosf(E): return B.OFF[:,B.es(*E)].sum()/B.TOFF
def fr(E):   # energy share of long-lived betas, from late counts
    h=B.H[:,:,:,B.ts(40,60)][...,0].sum((0,1,3,4)); return h[B.es(*E)].sum()/h[B.es(3.3,7.5)].sum()
def fit(t=(20,79),E=(3.3,7.5),d=0.,sd=.15,a8=11.3,ea=1.6,li9=.7,top=TOP,runs=None,tail=True,kl=0.,toy=None,full=False,res=False):
    D=B.data(E=E,t=t,runs=runs); T=D['T']; tm=(T[1:]+T[:-1])/2; f8=fr(E); K0=cosf(E)*D['nb']*1e-3; n=D['n']-D['acc']-li9*a8/11.3*D['x8']*f8*.9*expo(T,257.2); vn=np.maximum(D['n'],1); r=np.ones(len(B.RUN),bool) if runs is None else runs
    y=np.zeros(len(TL)-1); ya=y.copy(); k=0.
    for i in range(8): e=EL[1:]<=top[i]+1e-6; h=LL[r][:,i][:,e].sum((0,1,3)); y+=h[:,0]; ya+=h[:,1]; k+=Zr[i][e].sum()
    s=(TL[:-1]>=t[0]-1e-6)&(TL[1:]<=t[1]+1e-6); y=y[s].reshape(-1,2).sum(1); ya=ya[s].reshape(-1,2).sum(1); yn=y-ya; vy=y+ya; q8=.309
    if toy is not None: n,yn=toy(n,yn,vn,vy)
    KL=lambda p3,p4:(k+kl+.09*k**.5*0+p4*.1*k)*D['nb']*1e-3+q8*((a8+p3*ea)*(D['x8']-Zi8*D['nb']*1e-3)); S=n[tm>45].sum()/expo(T,29.)[tm>45].sum()
    late=tm>45; q8r=(yn-KL(0,0))[late].sum()/(n-K0-a8*D['x8']*f8)[late].sum()
    def f(p):
        e=p[0]*S*expo(T,p[1]); KM=K0*(1+.01*p[5])+(a8+p[3]*ea)*D['x8']*f8; c=p[2]*(tm/20)**p[6] if tail else 0.; l=yn-KL(p[3],p[4]); m=e+KM+(p[2]*l+p[2]*((tm/20)**p[6]-1)*(l-q8r*p[7]*S*expo(T,p[1])) if tail else 0.); v=vn+c**2*vy; return np.r_[(n-m)/np.sqrt(v),p[3],p[4],p[5],(p[6]-d)/sd,(p[7]-1)/.3,(0 if tail else p[2]*1e3)]
    o=least_squares(f,[.8,29.3,.8 if tail else 0.,0,0,0,d,1.],x_scale=[1,1,1,1,1,1,.1,1]); C=np.linalg.inv(o.jac.T@o.jac); nn=len(n); chi=(o.fun[:nn]**2).sum(); 
    if res: return tm,o.fun[:nn],n
    return dict(tau=o.x[1],err=C[1,1]**.5,R=o.x[2],d=o.x[6],a8=a8+o.x[3]*ea,chi2=chi,ndf=nn-(4 if tail else 2),kl=k)
def show(lab,**kw): o=fit(**kw); print(f"{lab:32s} tau {o['tau']:.2f}+-{o['err']:.2f}  T1/2 {o['tau']*ln2:.2f}  R {o['R']:.3f} d {o['d']:+.2f} A8 {o['a8']:.1f} chi2 {o['chi2']:.0f}/{o['ndf']}",flush=True); return o
if __name__=='__main__':
    for t in(16,18,20,22,25,28,32): show(f'cancel, from {t} ms',t=(t,79))
    show('d fixed 0',sd=1e-3); show('d .1 fixed',d=.1,sd=1e-3); show('d -.1 fixed',d=-.1,sd=1e-3); show('to 65 ms',t=(20,65)); show('L const +1 Hz',kl=1.); show('8Li fixed 11.3',ea=1e-3); show('8Li free',ea=50.)
    show('L up to 1.8',top=[2.3]*2+[1.8]*6); show('main 4.1-7.5',E=(4.1,7.5)); show('main 5.1-7.5',E=(5.1,7.5))
    b=B.RUN%2==0; show('even',runs=b); show('odd',runs=~b)
    print('no capture term'); 
    for t in(28,32,36,40): show(f'3.3-7.5 pure, from {t}',t=(t,79),tail=False)
    print('EB',B.EB[-25:])
    for E in((7.5,12.),(8.,13.),(8.5,13.)):
        try:
            for t in(16,20,25): show(f'{E} pure, from {t}',t=(t,79),E=E,tail=False)
        except Exception as e: print(E,repr(e))
