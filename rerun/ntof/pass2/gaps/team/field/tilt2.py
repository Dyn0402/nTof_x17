"""Event-level: t_loc = j(1 + s0 + sig*L + s1x*x+s1y*y) + beta*grad L + c0 + (cx x + cy y [+ quadratic]) with L = smoothed ln(T vrel) map from foil's clean cosmics.
gap: sig=-b/(1+b)~-.4, beta=-g/2(1+b) ~ -9 (x local tan is d/d(outward)); potential: sig=-1, beta=-g/2b~-22; gas: sig=-1, beta=0; lost charge sig=0,beta=0."""
import sys; sys.path[:0]=['/media/ucla/work/ntof_pass2/gaps/team/foil','/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/stage3']
import numpy as np,pandas as pd, fl
from scipy.interpolate import RectBivariateSpline
rng=np.random.default_rng(3); H='/media/ucla/work/ntof_pass2/'
STEP={'A':25,'C':25,'D':40}
def tmap(arm,half=None):
    h=STEP[arm]; E=np.arange(-200,200+h,h); n=len(E)-1; G=fl.fitter(arm); N=np.zeros((n,n)); D=np.zeros((n,n))
    for p in 'xy':
        d=fl.load(arm,p); vr=d['vf']/d['vf'].mean(); a,b=np.digitize(d['u'],E)-1,np.digitize(d['v'],E)-1; o=np.argsort(a*n+b,kind='stable'); key=(a*n+b)[o]
        ok=np.ones(len(key),bool)
        if half is not None: ok=(d['eid'][o]%2==half)
        for k in range(n*n):
            i=o[np.searchsorted(key,k):np.searchsorted(key,k+1)]; 
            if half is not None: i=i[d['eid'][i]%2==half]
            if len(i)<40: continue
            u,v=E[k//n]+h/2,E[k%n]+h/2
            if arm=='D' and (u>130 or (u<-120 and -75<v<60) or (p=='x' and 0<u<50)): continue
            T=G.fit(fl.med(d['S'][i]))[1]*vr[i].mean()
            if 550<T<1250: w=len(i); N[k//n,k%n]+=w; D[k//n,k%n]+=w*np.log(T)
    return E[:-1]+h/2,N,D/np.maximum(N,1)
def smooth(c,N,L,s):
    U,V=np.meshgrid(c,c,indexing='ij'); m=np.average(L,weights=N); q=lambda x,y,d=None:None
    def f(x,y):
        K=np.exp(-((x[:,None,None]-U)**2+(y[:,None,None]-V)**2)/2/s**2)*N/(N+100); w=K.sum((1,2)); dx=(U-x[:,None,None])/s**2; dy=(V-y[:,None,None])/s**2
        l=(K*(L-m)).sum((1,2))/w; gx=(K*dx*(L-m)).sum((1,2))/w-l*(K*dx).sum((1,2))/w; gy=(K*dy*(L-m)).sum((1,2))/w-l*(K*dy).sum((1,2))/w
        return l,gx,gy,w
    return f
def lines(arm):
    if arm=='D':
        L=pd.read_parquet(H+'d239/lines/bd_lines.parquet'); return dict(x=L.x_local_d,y=L.y_local_d,tx=-L.d_z_d/L.d_x_d,jx=-L.jz,ty=L.d_y_d/L.d_x_d,jy=L.jy)
    k=arm.lower(); g=1 if arm=='A' else -1; L=pd.read_parquet(H+'d239/lines/lines.parquet',columns=[f'{c}_{k}' for c in ('x_local','y_local','d_x','d_y','d_z','censored_window','gated')]+['jx','jy','sep_mm'])
    L=L[~L[f'censored_window_{k}'].astype(bool)]
    return dict(x=L[f'x_local_{k}'],y=L[f'y_local_{k}'],tx=L[f'd_x_{k}']/L[f'd_z_{k}'],jx=L.jx,ty=g*L[f'd_y_{k}']/L[f'd_z_{k}'],jy=g*L.jy)
def fit(l,p,f,B=30,quad=0,lim=160):
    x,y,t,j=[np.asarray(l[q],float) for q in ('x','y','t'+p,'j'+p)]; ok=np.isfinite(x+y+t+j)&(abs(x)<lim)&(abs(y)<lim)&(abs(j)<.5); x,y,t,j=x[ok],y[ok],t[ok],j[ok]
    Lh,gx,gy,w=f(x,y); g=gx if p=='x' else gy; X=[j,np.ones_like(j),x/100,y/100,j*Lh,g]
    if quad: X+=[(x/100)**2,(y/100)**2,x*y/1e4,j*x/100,j*y/100]
    X=np.array(X).T; r=t-j; 
    def sol(i):
        m=np.ones(len(i),bool)
        for _ in range(5): c=np.linalg.lstsq(X[i][m],r[i][m],rcond=None)[0]; e=r[i]-X[i]@c; s=1.4826*np.median(abs(e[m]-np.median(e[m]))); m=abs(e)<3*s
        return c
    c=sol(np.arange(len(r))); b=np.std([sol(rng.integers(0,len(r),len(r))) for _ in range(B)],0); return c[4],b[4],c[5],b[5],len(r),g.std(),Lh.std()
if __name__=='__main__':
    for arm in 'ACD':
        c,N,L=tmap(arm); np.savez(f'tmap_{arm}.npz',c=c,N=N,L=L); l=lines(arm)
        for s in ((20,30) if arm!='D' else (30,45)):
            f=smooth(c,N,L,s); 
            for quad in (0,1):
                S=[]
                for p in 'xy':
                    r=fit(l,p,f,quad=quad); S.append(r); 
                    nl=[]
                    if quad==0:
                        for kk in range(1,8):
                            R=lambda Z:(np.rot90(Z,kk%4) if kk<4 else np.rot90(Z,kk%4).T); nl.append(fit(l,p,smooth(c,R(N),R(L),s),B=2)[0:3:2])
                    n=np.array(nl).std(0) if nl else (np.nan,np.nan)
                    print(f'{arm}{p} smooth {s} quad {quad} n {r[4]} sig {r[0]:+.2f}±{r[1]:.2f} (null sd {n[0]:.2f})  beta {r[2]:+.1f}±{r[3]:.1f} mm (null sd {n[1]:.1f}) rms lnT {r[6]:.3f}',flush=True)
