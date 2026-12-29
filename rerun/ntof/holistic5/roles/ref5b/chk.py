import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): 
    import a28
from a28 import *
for r in np.unique(run):
    k=run==r
    if (n[k]>60).mean()>.02 and k.sum()>5: print('run',r,k.sum(),'on',on[k].any(),'n median',np.median(n[k]),'99%',np.percentile(n[k],99),'frac>60 %.2f'%(n[k]>60).mean())
b=S[S[:,1]>.1]; tb=b[:,0]; j=np.searchsorted(tb,t-.3)-1; last=t-tb[np.maximum(j,0)]; last[j<0]=1e9
print('in beam n pct',np.percentile(n[on],[1,50,90,99,99.9]),'>60:',(n[on]>60).sum())
bad=np.isin(run,[r for r in np.unique(run) if np.median(n[run==r])>45]); print('bad runs',np.unique(run[bad]))
for lo,hi in((0,15),(15,60),(60,120),(120,200),(200,300),(300,420),(420,600),(600,900),(900,1200),(1200,1800),(1800,3600),(3600,7200),(7200,2e4),(2e4,1e6)):
    w=(~bad)&(last>=lo)&(last<hi); y=Y(1,2.5)[w]
    if w.sum(): print('since last beam pulse %6d-%6d s'%(lo,hi),w.sum(),'rate 1-2.5 %.2f +- %.2f Hz ; 2.5-4.5 %.2f; mean 28Al decay rate index/7e12 %.3f; runs'%(y.mean()/LIVE,y.std()/w.sum()**.5/LIVE,Y(2.5,4.5)[w].mean()/LIVE,I['Al'][w].mean()),np.unique(run[w])[:6])
