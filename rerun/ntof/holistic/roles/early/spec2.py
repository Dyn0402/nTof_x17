from lib import *; import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':9}); fg,ax=plt.subplots(4,3,figsize=(16,17)); X={c:load(G[c]) for c in('none','B4C','3He','3He prod')}; C=dict(zip(X,('#888','#d08020','#2060b0','#203050')))
K=['PSSA1','PSSA2','PSSB1','PSSB2','PSSC1','PSSC2','PSSD1','PSSD2','WALA3','WALC3','WALB3','LIQA1']
for a,k in zip(ax.flat,K):
    for c,(P,H,Q,TE,AE) in X.items():
        if k not in H: continue
        i,j=np.searchsorted(TE,[3.9,12]); s=H[k][:,i:j].sum((0,1))/Q.sum(); a.step(AE[:-1],s,where='post',color=C[c],lw=1,label=c)
    a.set(xscale='log',yscale='log',title=k,ylim=(.01,3e3)); a.grid(alpha=.3)
ax[0,0].legend(); fg.tight_layout(); fg.savefig('look2.png',dpi=60)
