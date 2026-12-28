import numpy as np,json,sys
r=sys.argv[1];z=np.load(f'd/f_{r}.npz');TE=z['TE']/1e3;t=np.sqrt(TE[1:]*TE[:-1]);print(z['nb'],z['prot'],z['files']);tf=json.loads(str(z['tf']));print({k:(round(v[0][0]),round(v[0][1],3)) for k,v in tf.items()});print(sorted({k.split(';')[0] for k in z['keys']}))
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
fig,ax=plt.subplots(4,1,figsize=(18,18))
for a,f in zip(ax,('WAL','PSS','LIQ','SIL')):
    ks=[k for k in z.files if k.startswith('H_'+f)]
    if not ks: continue
    h=sum(z[k].sum(0) for k in ks)
    for lo,hi in((0,16),(4,9),(9,12),(12,16)) if f!='SIL' else ((0,16),):
        y=h[:,lo:hi].sum(1);n=4;yy=y[:len(y)//n*n].reshape(-1,n).sum(1);tt=t[:len(y)//n*n].reshape(-1,n).mean(1);a.step(tt,yy,lw=.6,label=f'{lo}-{hi} {y.sum():.2g}')
    a.set(xscale='log',yscale='log',xlim=(5,5000),title=f);a.legend();a.set_ylim(1)
    for E,l in((337,'Mn'),(5900,'Al'),(230,'Cu'),(579,'Cu'),(5.19,'Ag'),(4.906,'Au'),(1.457,'In'),(132,'Co'),(35.8,'Br'),(6.24,'Sb'),(18.8,'W')): a.axvline(1409.8/np.sqrt(E),color='k',lw=.4);a.text(1409.8/np.sqrt(E),2,l)
plt.savefig(f'look_{r}.png',dpi=65,bbox_inches='tight')
