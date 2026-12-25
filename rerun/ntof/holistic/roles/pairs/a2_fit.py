from lib import *
z=np.load('cache/acc.npz'); E=z['E']; LV=z['LV']; COS={'A':0,'C':0,'D':0,'B':0}
import sys
out=[]
for a in 'ACBD':
    n1,n2=z['n1'+a],z['n2'+a]; R=n1/LV*1e3
    for lo,hi in ((25,74),(25,40),(40,74),(16,74)):
        m=(E[:-1]>=lo)&(E[1:]<=hi); x=R[:,m].ravel(); N=n1[:,m].ravel(); k=n2[:,m].ravel(); ok=(N>200); x,N,k=x[ok],N[ok],k[ok]
        p=k.sum()/N.sum(); f=k/N; 
        for it in range(5):                                       # Poisson errors from the fit
            mu=np.full(len(f),p) if it==0 else b[0]+b[1]*x; W=N/np.maximum(mu,1e-5); M=np.c_[np.ones_like(x),x]; V=np.linalg.inv(M.T@(M*W[:,None])); b=V@M.T@(W*f)
        chi=((f-M@b)**2*W).sum(); out.append(dict(arm=a,range=f'{lo}-{hi}',a=100*b[0],ea=100*V[0,0]**.5,tau_us=b[1]*1e6,etau=V[1,1]**.5*1e6,chi2=chi,ndf=len(x)-2,raw=100*p,meanR=(x*N).sum()/N.sum()))
T=pd.DataFrame(out); print(T.round(3).to_string()); T.to_csv('own_fraction_fit.csv',index=False)
