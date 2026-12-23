"""read the simulated files (sim.py) as the data: T_box, free-shape fit, both halves; 'reads' = v_true*T_box/0.97"""
from cc import *
import glob
rng=np.random.default_rng(0); sh=Shape('D',20)
def show(name,S,g,v):
    n=len(S)
    if n<100: return
    b=box(S,'D'); f=sh.fit(med(S.astype(float))); e=np.std([box(S[rng.integers(0,n,n)],'D')[1] for _ in range(15)])
    print(f'{name:26s} n={n:5d} gap={g:5.2f} T_true={g/v*1e3:5.0f} t0={b[0]:4.0f} T_box={b[1]:5.0f}+-{e:3.0f} ratio={b[1]*v/g/1e3:.3f} reads={v*b[1]/1e3/.97:5.2f} mm | k={f[2]:5.2f}/us s={f[3]:4.0f} Tfree={f[1]:4.0f} b/a={b[3]/b[2]:5.2f} q={np.median(S.clip(0).sum(1)):.0f}',flush=True)
for f in sys.argv[1:] or sorted(glob.glob('out/s_*.npz')):
    z=np.load(f); nm=os.path.basename(f)[2:-4]
    for p in 'xy':
        ok=(z[p+'_nsig']>=5)&(z[p+'_ncl']==1)&(z[p+'_smax']<3370)
        for lab,m in (('all',ok),('x<0',ok&(z['u']<0)),('x>0',ok&(z['u']>0))): show(f'{nm} {p} {lab}',z[p+'_S'][m],z['gap'][m].mean(),z['v'][m].mean())
z=np.load('out/pool_D.npz'); x=199.29-z['x_cen']
for p in 'xy':
    ok=(z[p+'_nsig']>=5)&(z[p+'_ncl']==1)&(z[p+'_smax']<3370)&(np.abs(x)<130)
    for lab,m in (('x<0',ok&(x<0)),('x>0',ok&(x>0))): show(f'DATA {p} {lab}',z[p+'_S'][m],29.4,29.7)
