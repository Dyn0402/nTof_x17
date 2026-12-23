"""D (and A, C) column duration within fixed x bins vs charge, angle, noise proxy, y, run period."""
from cc import *
rng=np.random.default_rng(0)
def ln(tag,S,arm,sh):
    n=len(S)
    if n<120: return
    b=box(S,arm); f=sh.fit(med(S.astype(float))); B=np.array([box(S[rng.integers(0,n,n)],arm)[:2] for _ in range(12)]); 
    print(f'{tag:34s} n={n:5d} t0={b[0]:5.0f} T={b[1]:5.0f}+-{B[:,1].std():3.0f} end={b[0]+b[1]:5.0f}+-{B.sum(1).std():3.0f} | k={f[2]:5.2f} s={f[3]:4.0f} Tfree={f[1]:4.0f}',flush=True)
for arm in (sys.argv[1] if len(sys.argv)>1 else 'D'):
    z=np.load(f'out/pool_{arm}.npz'); sh=Shape(arm,20); x=199.29-z['x_cen']; y=z['y_cen']-199.29
    for p in 'xy':
        ok=(z[p+'_nsig']>=5)&(z[p+'_ncl']==1)&~z[p+'_sat'].astype(bool); S=z[p+'_S']; t=np.abs(z[p+'_tan_pass']); q=z[p+'_q']/np.hypot(1,np.hypot(z['x_tan_pass'],z['y_tan_pass']))
        noise=S[:,-2:].std(1) if False else np.abs(np.diff(S[:,16:],axis=1)).max(1)/S.max(1)
        for lo,hi in ((-110,-60),(-60,-10),(50,110)):
            m=ok&(x>=lo)&(x<hi)
            if arm!='D' and m.sum()>8000: m&=rng.random(len(m))<8000/m.sum()
            for nm,v in (('charge',q),('|tan|',t),('y',y),('time',z['tm'].astype(float)),('smax',z[p+'_smax'])):
                e=np.quantile(v[m],[0,.25,.5,.75,1]); 
                for i in range(4):
                    k=m&(v>=e[i])&(v<=e[i+1]); ln(f'{arm}{p} x[{lo},{hi}] {nm} {np.median(v[k]):.3g}',S[k],arm,sh)
