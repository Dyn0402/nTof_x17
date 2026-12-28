import numpy as np,sys
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
rs=sys.argv[2:];tag=sys.argv[1];C={}
for r in rs:
    z=np.load(f'd/f_{r}.npz');TE=z['TE']/1e3
    for k in z.files:
        if k.startswith('H_'):C[k[2:5]]=C.get(k[2:5],0)+z[k].sum(0)
t=np.sqrt(TE[1:]*TE[:-1]);R={'Mn':(337,2375,1098),'Al':(5900,),'Cu':(230,579,2045,2550),'Ag':(5.19,16.3,51.6),'Au':(4.906,60),'In':(1.457,3.85,9.07),'Co':(132,),'Br':(35.8,101,136),'Sb':(6.24,15.4,21.4),'W':(4.15,7.6,18.8,21.1),'Ta':(4.28,10.4),'Fe':(1151,),'As':(47,),'Zn':(223,),'Sn':(1.1e2,),'I':(20.4,31.2,37.7),'Cl':(398,),'Bi':(800,),'Cd':(18.4,27.5)}
fig,ax=plt.subplots(6,1,figsize=(20,24));i=0
for f,cl in(('WAL',(0,16)),('WAL',(4,9)),('WAL',(9,14)),('PSS',(4,9)),('PSS',(9,14)),('SIL',(0,16))):
    y=C[f][:,cl[0]:cl[1]].sum(1);n=3 if f!='SIL' else 8
    yy=y[:len(y)//n*n].reshape(-1,n).sum(1);tt=np.exp(np.log(t[:len(y)//n*n]).reshape(-1,n).mean(1));q=(tt>8)&(tt<3000);x=np.log(tt[q]);v=yy[q]
    g=np.ones(len(v))>0;L=np.log(np.maximum(v,1))
    for _ in range(6):
        p=np.polynomial.chebyshev.Chebyshev.fit(x[g],L[g],16,w=np.sqrt(v[g]+1));res=v/np.exp(p(x))-1;s=1/np.sqrt(v+1);g=np.abs(res)<np.maximum(3*s,.006)
    a=ax[i];i+=1;a.errorbar(tt[q],100*res,100*s,fmt='-',lw=.7,elinewidth=.4);a.set(xscale='log',title=f'{tag} {f} {cl}');a.axhline(0,color='k',lw=.4);m=np.percentile(np.abs(100*res),99.3);a.set_ylim(-1.3*m,1.5*m)
    a.set_xticks([10,20,30,40,50,60,80,100,150,200,300,400,500,600,700,1000,2000]);a.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    for e,E in R.items():
        for w in E: a.axvline(19.5/np.sqrt(2*w/939.565e6)/299.79,color='r',lw=.4);a.text(19.5/np.sqrt(2*w/939.565e6)/299.79,-1.2*m,e,fontsize=8)
plt.savefig(f'res_{tag}.png',dpi=60,bbox_inches='tight')
