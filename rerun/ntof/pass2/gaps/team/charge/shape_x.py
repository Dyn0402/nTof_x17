from cc import *
rng=np.random.default_rng(0)
for arm in 'ACD':
    z=np.load(f'out/pool_{arm}.npz'); sh=Shape(arm,20)
    for p in 'xy':
        ok=(z[p+'_nsig']>=5)&(z[p+'_ncl']==1)&~z[p+'_sat'].astype(bool); x=199.29-z['x_cen']; S=z[p+'_S']
        for lo in range(-200,200,50):
            i=np.flatnonzero(ok&(x>=lo)&(x<lo+50)); n=len(i)
            if n<150: continue
            if n>6000: i=rng.choice(i,6000)
            b=box(S[i],arm); y=med(S[i].astype(float)); f=sh.fit(y); g=sh.fit(y,fixk=0.0); 
            print(arm,p,f'{lo+25:5d} n={n:5d} box t0={b[0]:5.0f} T={b[1]:5.0f} end={b[0]+b[1]:5.0f} b/a={b[3]/b[2]:5.2f} | free t0={f[0]:4.0f} T={f[1]:4.0f} end={f[0]+f[1]:4.0f} k={f[2]:5.2f}/us s={f[3]:4.0f} c={f[4]:5.1f} | k0 T={g[1]:4.0f} s={g[3]:4.0f} c={g[4]:5.1f} |',' '.join(f'{100*q:3.0f}' for q in y),flush=True)
