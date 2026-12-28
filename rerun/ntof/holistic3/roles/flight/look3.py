import numpy as np,sys
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
r=sys.argv[1];z=np.load(f'd/f_{r}.npz');TE=z['TE']/1e3;t=np.sqrt(TE[1:]*TE[:-1]);q=(t>350)&(t<900);n=6;fig,ax=plt.subplots(4,3,figsize=(18,16))
def res(y):
    v=y[q];v=v[:len(v)//n*n].reshape(-1,n).sum(1);T=t[q][:len(v)*n].reshape(-1,n).mean(1);o=(T<470)|(T>700);x=np.log(T/580);p=np.polyfit(x[o],np.log(np.maximum(v[o],1)),2,w=np.sqrt(v[o]));m=np.exp(np.polyval(p,x));return T,v/m-1,1/np.sqrt(m),m
for a in range(4):
    for j,f in enumerate(('WAL','PSS')):
        for hi,l in((0,'low PI'),(1,'high PI')):
            y=sum(z[k][hi][:,4:9].sum(1) for k in z.files if k.startswith('H_'+f+'ABCD'[a]));T,R,s,m=res(y);ax[a,j].errorbar(T,100*R,100*s,label=l)
        ax[a,j].legend(title=f+'ABCD'[a]);ax[a,j].grid()
A=z['AE']
for f,a in(('WAL',ax[0,2]),('PSS',ax[1,2])):
    y=sum(z[k].sum(0) for k in z.files if k.startswith('H_'+f));B=(t>530)&(t<620);S=((t>450)&(t<500))|((t>660)&(t<740));pk=y[B].sum(0);sd=y[S].sum(0);w=np.log(620/530)/(np.log(500/450)+np.log(740/660));ex=pk-sd*w;a.errorbar(np.sqrt(A[1:]*A[:-1]),ex/sd/w,np.sqrt(pk+sd*w*w)/sd/w);a.set(xscale='log',title=f+' excess/baseline vs amp mV');a.set_ylim(-.1,.3);a.grid()
y=sum(z[k].sum(0)[:,4:12].sum(1) for k in z.files if k[2:5] in('WAL','PSS'));T,R,s,m=res(y);ax[2,2].errorbar(T,100*R,100*s);ax[2,2].grid()
for E,l in((6.24,'Sb'),(5.19,'Ag'),(4.906,'Au'),(6.67,'U'),(4.15,'W'),(7.6,'W'),(4.28,'Ta'),(8.05,'Sm')): x=19.5/np.sqrt(2*E/939.565e6)/299.79;ax[2,2].axvline(x,color='r');ax[2,2].text(x,-2,l)
plt.savefig(f'zoom_{r}.png',dpi=55,bbox_inches='tight')
