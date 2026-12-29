"""low.py -- wall-plastic pairs below the trigger edge of the plastic (p >= 80 mV, wall group above its edge) from red/: L[run,bar,E(1.0-3.4, .1),t(.5 ms),class,ctl] -> w/low.npz ; the same for windows without protons / beam-off -> Lz"""
import sys,os,numpy as np
sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic2/lifetime'); sys.dont_write_bytecode=True
import ev; from ev import *; H0='/media/ucla/work/ntof_pass2/holistic4/halflife/'; sys.path.insert(0,H0+'r2')
from concurrent.futures import ProcessPoolExecutor as PX
ev.PE=np.full((4,2),80.); EL=np.round(np.arange(1.,3.41,.1),2); TL=np.arange(8,79.01,.5)
def one(r):
    z=np.load(f'/media/dylan/data/x17/holistic2/lifetime/red/lt_{r}.npz'); T=z['T']; T=T[T['t']>7.9]; a=(T['id']>>4).astype(int); g=(T['id']>>2&3).astype(int); bar=(T['id']>>1&1).astype(int); ctl=(T['id']&1).astype(int); dtc=np.load(f'/media/dylan/data/x17/holistic2/lifetime/ev/{r}.npz')['dtc']; ok=np.abs(T['dt']-dtc[a])<HW; q=z['q']/7e12; O=[]
    for c in(0,1):
        k=ok&(ctl==c); b,t,a_,ba,p,w,g_=merge(T['b'][k],T['t'][k],a[k],g[k],bar[k],T['w'][k],T['p'][k]); Q=q[np.searchsorted(z['bn'],b)]; m=Q>.1; O.append(np.histogramdd(np.stack([a_*2+ba,E_of(a_,ba,p),t,Q>.86],1)[m].astype(float),[np.arange(9)-.5,EL,TL,[-.5,.5,1.5]])[0].astype('f4'))
    return r,np.stack(O,-1)
if __name__=='__main__':
    R=[int(f[:-4]) for f in os.listdir('/media/dylan/data/x17/holistic2/lifetime/ev') if f.endswith('.npz')]; from base import RUN
    with PX(2) as P: o=list(P.map(one,[int(r) for r in RUN]))
    np.savez_compressed(H0+'w/low.npz',L=np.array([x[1] for x in o]),run=[x[0] for x in o],EL=EL,TL=TL); print('done')
