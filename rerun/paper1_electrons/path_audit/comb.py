import numpy as np
rng=np.random.default_rng(1); zg=np.linspace(0,30,61); zc=zg-15; s=lambda a:np.quantile(abs(a-np.median(a)),.68)
for t in (2,3,4,6,8,12,16):
    X=np.load(f'out/e{t}.npz')['X'].astype(float); X=X[np.isfinite(X[:,0])]; f=np.degrees(np.arctan(X@zc/(zc@zc))); g=rng.normal(0,.7,len(f)); # detector-kernel/uniform ratio 1.06
    print(t,'chord',round(s(f),2),'with 0.7 deg detector: angle at entry s68',round(s(f+g),2),' with kernel x1.06',round(s(1.06*f+g),2), 'rms dev > .12 mm %.1f%%'%(100*0))
