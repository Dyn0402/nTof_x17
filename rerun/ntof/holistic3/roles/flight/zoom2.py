import numpy as np,sys
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
S=dict(a.split('=') for a in sys.argv[2:]);W=((14,24,4),(24,60,6),(60,110,6),(100,400,12),(380,900,12));fig,ax=plt.subplots(len(W),2,figsize=(22,24))
for l,rs in S.items():
    Y={}
    for r in rs.split(','):
        z=np.load(f'd/f_{r}.npz');TE=z['TE']/1e3
        for k in z.files:
            if k[:5] in('H_WAL','H_PSS'): Y[k[2:5]]=Y.get(k[2:5],0)+z[k].sum(0)[:,4:13].sum(1)
    t=np.sqrt(TE[1:]*TE[:-1])
    for j,f in enumerate(('WAL','PSS')):
        for i,(lo,hi,n) in enumerate(W):
            q=(t>lo)&(t<hi);v=Y[f][q];v=v[:len(v)//n*n].reshape(-1,n).sum(1);T=np.exp(np.log(t[q][:len(v)*n]).reshape(-1,n).mean(1));x=np.log(T/T[0]);p=np.polyfit(x,np.log(np.maximum(v,1)),1,w=np.sqrt(v));m=np.exp(np.polyval(p,x));ax[i,j].errorbar(T,v/m,np.sqrt(v)/m,label=l,lw=.9);ax[i,j].set_xscale('log');ax[i,j].grid(which='both',alpha=.5);ax[i,j].set_title(f)
            ax[i,j].xaxis.set_minor_formatter(plt.ScalarFormatter());ax[i,j].legend()
for a in ax.flat:
    lo,hi=a.get_xlim()
    for nm,Es in {'Mn':(337,1098,2375),'Al':(5904,),'Cu':(230,579,2045),'Ag':(5.19,16.3,30.4,51.6),'Au':(4.906,60),'Br':(35.8,101,136),'Sb':(6.24,15.4,21.4,29.7),'W':(4.15,7.6,18.8,21.1),'Cl':(398,),'Fe':(1151,),'As':(47,),'Bi':(800,),'I':(20.4,31,37.7),'Mo':(12.1,45),'Zn':(223,),'U':(6.67,20.9,36.7)}.items():
        for E in Es:
            T=19.45/np.sqrt(2*E/939.565e6)/299.79
            if lo<T<hi: a.axvline(T,color='r',lw=.5);a.text(T,a.get_ylim()[0],nm)
plt.savefig(f'z2_{sys.argv[1]}.png',dpi=50,bbox_inches='tight')
