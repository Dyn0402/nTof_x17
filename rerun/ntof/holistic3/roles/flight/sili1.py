import numpy as np
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
z=np.load('d/sili_a.npz');H=z['H'];print(H.shape,z['N'].sum(0),len(z['used']),z['used'][[0,-1]]);TE=z['TE']/1e3;t=np.sqrt(TE[1:]*TE[:-1])
h=H.sum((0,1));print('detn',h.sum((1,2)));fig,ax=plt.subplots(3,1,figsize=(18,15))
for dn in range(8):
    if h[dn].sum()==0: continue
    for a,b in((10,20),(20,40),(40,60),(60,120),(120,1000)):
        q=(t>a)&(t<b);ax[0].step(np.arange(40)*.5,h[dn][q].sum(0)/h[dn][q].sum(),label=f'{dn} {a}-{b}',lw=.7)
ax[0].legend(ncol=4,fontsize=6);ax[0].set_yscale('log')
y=h[1:5][:,:,12:].sum((0,2)) if h[1:5].sum() else h.sum((0,2))
for a,(lo,hi,n,dg) in zip(ax[1:],((5,60,8,9),(45,1500,6,9))):
    q=(t>lo)&(t<hi);v=y[q];v=v[:len(v)//n*n].reshape(-1,n).sum(1);T=t[q][:len(v)*n].reshape(-1,n).mean(1);x=np.log(T);g=np.ones(len(v))>0
    for _ in range(6): p=np.polynomial.chebyshev.Chebyshev.fit(x[g],np.log(v[g]+1),dg,w=np.sqrt(v[g]+1));m=np.exp(p(x));r=v/m-1;s=1/np.sqrt(m);g=(np.abs(r)<2.5*s)
    a.errorbar(T,100*r,100*s,fmt='.-');a.set_xscale('log');a.grid(which='both')
    for E in(336.7,5904,34700,2375,1097,88000,230,579): 
        T0=18.42/np.sqrt(2*E/939.565e6)/299.79
        if lo<T0<hi: a.axvline(T0,color='r')
    print('counts/bin',v[::20])
plt.savefig('sili1.png',dpi=60,bbox_inches='tight')
