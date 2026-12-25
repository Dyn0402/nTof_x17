"""fit1.py -- time shape of the emulated triggers per run, 3.5-20 ms: a*thin(1/v) + d*black(flux) + b*exp(-t/29.14) + cosmics fixed"""
from lib import *; from scipy.optimize import nnls; import sys
B=np.r_[np.arange(3.5,12,.5),np.arange(12,20.1,1.)]; SH=np.stack([shape(B,.5),shape(B,0.),np.diff(-np.exp(-B/29.14))],1)
RR=[int(x) for x in sys.argv[1:]] or [int(f[-10:-4]) for f in sorted(glob.glob(D+'coinc/pairs_*.npz'))]
for r in RR:
    P,dt,bl,q=prep(r)
    if len(bl)<50: continue
    T=trig(P,dt=dt); S=trig(P,dt=dt,shift=150.); 
    for lab,ar in(('all',range(4)),('B',[1])):
        n=np.histogram(T['t'][np.isin(T['a'],ar)],B)[0]; s=np.histogram(S['t'][np.isin(S['a'],ar)],B)[0]; y=(n-s)/q.sum()-.025*np.diff(B)*len(bl)/q.sum()*(len(ar)/4); e=np.sqrt(n+s+1)/q.sum()
        for m in([0,2],[1,2],[0,1,2]):
            A=SH[:,m]/SH[:,m].sum(0); x,_=nnls(A/e[:,None],y/e); C=np.linalg.pinv((A/e[:,None]).T@(A/e[:,None])); c2=(((A@x-y)/e)**2).sum()
            print(r,lab,'thin/black/12B'.split('/') if 0 else m,np.round(x,2),'+-',np.round(np.diag(C)**.5,2),f'chi2 {c2:.0f}/{len(y)-len(m)}  B25-equiv(trig/pulse all t) {x[-1]/SH[:,2].sum():.1f}')
