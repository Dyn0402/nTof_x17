import numpy as np,sys,os,glob; np.set_printoptions(linewidth=240,suppress=True,precision=2)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig,ax=plt.subplots(2,4,figsize=(20,9)); 
for r,c in ((224345,'C0'),(224450,'C1'),(224457,'C2'),(224570,'k')):
    if not os.path.exists(f'r_{r}.npz'): continue
    z=np.load(f'r_{r}.npz'); TE,AE=z['TE'],z['AE']; i,j,l,m=np.searchsorted(TE,[1.0079,20.2,32,79]); A=np.sqrt(AE[1:]*np.maximum(AE[:-1],4))
    for q,k in enumerate(a+b for a in 'ABCD' for b in '12'):
        if 'H_'+k not in z.files: continue
        H=z['H_'+k]; Q=z['Q_'+k[0]]; x=ax.flat[q]; w=np.diff(np.log(np.maximum(AE,4)))
        for (u,v),ls in (((i,j),'-'),((l,m),':')):
            h=H[u:v].sum(0)/Q/w; h=h[1:].reshape(-1,3)[:133].mean(1) if len(h)%3 else h; y=H[u:v].sum(0)[1:]; n=len(y)//4*4; x.loglog(np.exp(np.log(A[1:][:n]).reshape(-1,4).mean(1)),y[:n].reshape(-1,4).sum(1)/Q/w[1]/4,ls,c=c,label=f'{r}' if ls=='-' else None)
        x.set_title(k); x.set_xlim(5,2000); x.set_ylim(.05,3e4); x.legend(); x.grid(alpha=.3,which='both')
plt.tight_layout(); plt.savefig('spec.png',dpi=60)
