"""brfit.py TAG runs [f=PSS] -- each bromine resonance alone: height+extra path H (thin sample, Doppler at 300 K), then the line through all: v*t0 + H"""
import sys,numpy as np,rf
from scipy.optimize import least_squares
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
I=[('35_79_Bromine',.507,79),('35_81_Bromine',.493,81)]
Eg=np.exp(np.arange(np.log(8),np.log(900),1.5e-4)); 
def dop(s,A,T=.0253):
    o=np.empty_like(s);k=max(1,20)
    for i0 in range(0,len(Eg),4000):
        E=Eg[min(i0+2000,len(Eg)-1)];sg=np.sqrt(2*E*T/A)/E/1.5e-4;x=np.arange(-int(4*sg)-1,int(4*sg)+2);g=np.exp(-.5*(x/sg)**2);g/=g.sum();a=max(0,i0-len(x));b=min(len(Eg),i0+4000+len(x));c=np.convolve(s[a:b],g,'same');o[i0:i0+4000]=c[i0-a:i0-a+len(o[i0:i0+4000])]
    return o
BR=sum(a*dop(np.interp(Eg,*rf.xs('Capture',n)),A) for n,a,A in I); br=lambda E:np.interp(E,Eg,BR)
W=[('35.8',35.8,205,262,4,3),('53.7',53.7,179,204,4,2),('101',101.1,132,150,4,2),('135.5',135.5,114,130,4,2),('239',238.5,86,98,3,2),('318',318,74.5,83,3,2)]
def load(runs,f,a0,a1):
    Y=0
    for r in runs:
        z=np.load(f'd/f_{r}.npz');TE=z['TE']/1e3
        for k in z.files:
            if k[:2]=='H_' and k[2:2+len(f)]==f: Y=Y+z[k].sum(0)[:,a0:a1].sum(1)
    return Y,TE
def one(Y,TE,w,t0=0):
    nm,E0,lo,hi,n,dg=w;t=np.sqrt(TE[1:]*TE[:-1]);i0=np.searchsorted(t,lo);m=(np.searchsorted(t,hi)-i0)//n;v=Y[i0:i0+m*n].reshape(m,n).sum(1);T=np.sqrt(TE[i0:i0+m*n:n]*TE[i0+n:i0+m*n+1:n]);x=np.log(T/np.sqrt(lo*hi));s0=br(np.linspace(E0*.97,E0*1.03,500)).max()
    mod=lambda q:np.exp(np.polyval(q[2:],x))*(1+q[1]*rf.fold(T,q[0],E0,lambda E:br(E)/s0,t0))
    b=[least_squares(lambda q:(v-mod(q))/np.sqrt(v+1),[h,.3]+[0]*dg+[np.log(v.mean())],x_scale=[.05,.05]+[.1]*(dg+1)) for h in(19.5,19.7,19.9)];r=min(b,key=lambda r:r.cost);C=np.linalg.pinv(r.jac.T@r.jac);return r.x,np.sqrt(np.diag(C)),2*r.cost,len(v)-len(r.x),T,v,mod(r.x),np.exp(np.polyval(r.x[2:],x))
if __name__=='__main__':
    a=[x for x in sys.argv[2:] if x.isdigit()];o=dict(x.split('=') for x in sys.argv[2:] if '=' in x);f=o.get('f','PSS');Y,TE=load(a,f,int(o.get('a0',3)),int(o.get('a1',13)))
    fig,ax=plt.subplots(2,4,figsize=(18,8));H=[]
    for w,x in zip(W,ax.flat):
        q,e,c2,nd,T,v,m,b=one(Y,TE,w);s=max(1,(c2/nd)**.5);H.append((rf.vel(w[1]),q[0],e[0]*s));print(f'{sys.argv[1]} {f} Br {w[0]:6s} H {q[0]:.3f} +- {e[0]*s:.3f}  A {q[1]:.3f} +- {e[1]:.3f}  chi2 {c2:.0f}/{nd}',flush=True)
        x.errorbar(T,v/b,np.sqrt(v)/b,fmt='.k');x.plot(T,m/b,'C3');x.set_title(f'{w[0]} eV')
    H=np.array(H);w=1/H[:,2];p,C=np.polyfit(H[:,0]*1.,H[:,1],1,w=w,cov='unscaled');r=(H[:,1]-np.polyval(p,H[:,0]))*w;mn=np.average(H[:,1],weights=w**2)
    print(f'  common H {mn:.3f} +- {1/np.sqrt((w**2).sum()):.3f} chi2 {(((H[:,1]-mn)*w)**2).sum():.1f}/{len(H)-1};  with free time zero: H {p[1]:.3f} +- {C[1,1]**.5:.3f}, t0 {-p[0]:.2f} +- {C[0,0]**.5:.2f} us, chi2 {(r**2).sum():.1f}/{len(H)-2}')
    ax.flat[7].errorbar(H[:,0],H[:,1],H[:,2],fmt='o');plt.savefig(f'br_{sys.argv[1]}_{f}.png',dpi=55,bbox_inches='tight')
