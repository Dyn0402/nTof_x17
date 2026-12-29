"""tail.py -- lifetime with the capture time shape from pairs of 1.0-2.3 MeV (no power law). chi2 fit in 1 ms bins: main = Q e(t;tau) + R (t/20)^d [low - k_low - acc] + K. -> tail.csv"""
from corr import *; from scipy.optimize import least_squares; import pandas as pd
l=np.load('w/low.npz'); L=l['L'].astype(float); EL=l['EL']; TL=l['TL']; z=np.load('w/lowz.npz'); Z=z['Z'].sum(0)/z['n'].sum()/.08; Zi=z['i8'].sum()/z['n'].sum(); assert (l['run']==RUN).all(); eZ=np.sqrt(z['Z'].sum(0))/z['n'].sum()/.08
TOP=np.array([2.6,2.6,2.3,2.3,2.3,2.3,2.3,2.3]); R=[]
def low(bars,cls,runs,top,g=None):
    r=np.ones(len(RUN),bool) if runs is None else runs; y=0;ac=0;k=0;ek=0;X=[]
    for i in bars:
        e=EL[1:]<=top[i]+1e-6; h=L[r][:,i][:,e][...,list(cls),:].sum((0,3)); h=h.reshape(h.shape[0],-1,2,2).sum(2)
        if g is not None: # correction for a gain g(t) %: counts move by -g d(E n)/dE integrated : upper edge flux minus lower edge flux; lower edge = 80 mV
            t=(TL[:-1:2]+TL[2::2])/2; n=h[...,0]; j=np.flatnonzero(n[:,:20].sum(1)>0); lo=j[0]; E0=E_of(i//2,i%2,80.); up=n[-1]/.1*EL[1:][e][-1]; dn=n[lo+1]/.1*E0; y=y+n.sum(0)+(up-dn)*0+(-1)*(dn-up)*g(t)*.01
        else: y=y+h[...,0].sum(0)
        ac=ac+h[...,1].sum(0); k+=Z[i][e].sum(); ek+=(eZ[i][e]**2).sum()
    return y,ac,k,ek**.5
def go(lab,bars=range(8),cls=(0,1),runs=None,t=(20,79),a8=11.3,ea=1.6,sd=.15,li9=.7,top=TOP,g=None,q=False,kf=0.,E=(3.3,7.5),toy=None,d0=0.):
    d=data(E=E,t=t,bars=bars,cls=cls,runs=runs); f_=1. if E==(3.3,7.5) else FR(E); d=dict(d,x8=d['x8']*f_); xl=d['x8']/f_; T=d['T']; dt=np.diff(T); nb=d['nb']; y,ac,k,ek=low(bars,cls,runs,top,g); s=(TL[:-1:2]>=t[0]-1e-6)&(TL[2::2]<=t[1]+1e-6); y,ac=y[s],ac[s]; ac=np.poly1d(np.polyfit(T[:-1],ac,3))(T[:-1]); tm=(T[1:]+T[:-1])/2
    cos=OG[list(bars)][:,es(*E)].sum()/TOFF*nb*1e-3; n=d['n']-li9*a8/11.3*d['x8']*.9*expo(T,257.2)-d['acc']; x8=d['x8']
    late=tm>45; rat=np.clip(((y-ac-k*nb*1e-3)[late].sum())/max((n-cos-a8*x8)[late].sum(),1),0,3)   # 12B low / main, also for 8Li
    def yl(p): return y-ac-(k+kf+p[5]*ek)*nb*1e-3-(a8+p[4]*ea)*(x8-Zi*nb*1e-3*f_)*rat
    # low = q12 e + g ; q12 fixed by ratio `rat` of late counts minus tail iteratively: use p[6]
    def f(p,full=False):
        e=expo(T,p[1])*1e-0; gl=yl(p)-p[2]*rat*S*e; m=p[0]*S*e+p[3]*(tm/20)**p[6]*gl+cos+(a8+p[4]*ea)*x8; v=np.maximum(m+d['acc'],1)+(p[3]*(tm/20)**p[6])**2*(y+ac); r=(n-m)/np.sqrt(v); return m if full else np.r_[r,p[4],p[5],(p[6]-d0)/sd,(p[2]/p[0]-1)/.3]
    if toy is not None: n,y=toy(n,y)
    S=(n-cos-a8*x8)[late].sum()/expo(T,29.)[late].sum(); o=least_squares(f,[1,29.3,1,.3,0,0,0],x_scale=[1,1,1,.3,1,1,.1]); C=np.linalg.inv(o.jac.T@o.jac); chi=(o.fun[:len(n)]**2).sum(); p=o.x; gl=yl(p)-p[2]*rat*S*expo(T,p[1]); R.append(dict(what=lab,tau=p[1],err=C[1,1]**.5,R=p[3],d=p[6],ed=C[6,6]**.5,chi2=chi,ndf=len(n)-4,k_low=k,rat=rat))
    if not q: print(f"{lab:34s} tau {p[1]:.2f}+-{C[1,1]**.5:.2f} R {p[3]:.3f} d {p[6]:+.2f}+-{C[6,6]**.5:.2f} A8 {a8+p[4]*ea:.1f} chi2 {chi:.0f}/{len(n)-4}",flush=True)
    return p[1],C[1,1]**.5,gl,T,p
if __name__=='__main__':
    setE(corrected(None)); o=go('base'); T=o[3]; tm=(T[1:]+T[:-1])/2; g=o[2]; ii=[0,2,5,8,12,16,20,25]; print('tail / t^-4, norm at 20-21:',[(round(tm[j],0),round(g[j]/g[0]*(tm[j]/tm[0])**4,2)) for j in ii])
    for t in(16,18,22,25,28): go(f'from {t} ms',t=(t,79))
    go('d = 0',sd=.001); go('d free (1)',sd=1.); go('low constant +1 Hz',kf=1.); go('low constant -1 Hz',kf=-1.); go('low up to 1.9 MeV',top=np.array([2.3,2.3]+[1.9]*6)); go('low up to 3 MeV',top=np.full(8,2.9))
    AA=[(4.10,.70),(2.04,.60),(3.08,.62),(2.02,.64)]; q=np.array([go('arm '+'ABCD'[a]+' own 8Li',bars=(2*a,2*a+1),a8=AA[a][0],ea=AA[a][1])[:2] for a in range(4)]); w=1/q[:,1]**2; m=(w*q[:,0]).sum()/w.sum(); print('arms',m.round(2),round(w.sum()**-.5,2),'chi2',(w*(q[:,0]-m)**2).sum().round(1))
    go('even',runs=RUN%2==0); go('odd',runs=RUN%2==1); go('dedicated',cls=(1,)); go('parasitic',cls=(0,)); go('8Li 9.7',a8=9.7,ea=.01); go('8Li 12.9',a8=12.9,ea=.01); go('8Li 11.3 fixed',ea=.01); go('9Li 0',li9=0.)
    for Tr in(5,10,20,40):
        gf=lambda t:-1.*np.exp(-(t-20)/Tr); setE(corrected(lambda i,E,t:gf(t))); go(f'corrected for -1 % at 20 ms, T={Tr}',g=gf)
    pd.DataFrame(R).to_csv('tail.csv',index=False)
