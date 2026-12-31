"""red.py -- per beam window: low pairs (1.0-2.6/2.3) and main triggers (3.3-7.5) per bar and ms 16-79, ctl 0/1; stored per event for later grouping -> red.npz"""
import sys,os,numpy as np; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic2/lifetime'); os.chdir('/media/ucla/work/ntof_pass2/holistic2/lifetime'); import ev; from ev import *
D0='/media/dylan/data/x17/holistic2/lifetime/'; ev.PE=np.full((4,2),80.)
def one(r):
    z=np.load(f'{D0}red/lt_{r}.npz'); T=z['T']; T=T[T['t']>12]; d=np.load(f'{D0}ev/{r}.npz'); dtc=d['dtc']; i=T['id']; a=(i>>4).astype(int); g=(i>>2&3).astype(int); bar=(i>>1&1).astype(int); ctl=(i&1).astype(int); ok=np.abs(T['dt']-dtc[a])<HW; O=[]
    for c in(0,1):
        k=ok&(ctl==c); b,t,a_,ba,p,w,g_=merge(T['b'][k],T['t'][k],a[k],g[k],bar[k],T['w'][k],T['p'][k]); E=E_of(a_,ba,p); q=a_*2+ba; m=(E>=1)&(E<np.where(q<2,2.6,2.3)); O.append(np.rec.fromarrays([np.full(m.sum(),r,'i4'),b[m].astype('i4'),t[m].astype('f4'),q[m].astype('i1'),np.full(m.sum(),c,'i1'),np.full(m.sum(),0,'i1')],names='run,b,t,i,ctl,s'))
    T=d['T']; m=(T['t']>12)&(T['E']>=3.3)&(T['E']<7.5); T=T[m]; O.append(np.rec.fromarrays([np.full(len(T),r,'i4'),T['b'],T['t'],(T['a']*2+T['bar']).astype('i1'),T['ctl'],np.full(len(T),1,'i1')],names='run,b,t,i,ctl,s'))
    return np.concatenate([np.asarray(o) for o in O])
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor as PX
    R=np.load('/media/dylan/data/x17/holistic2/ref_life/ref.npz')['run']
    with PX(3) as P: o=list(P.map(one,[int(r) for r in R]))
    o=np.concatenate(o); np.save('/media/ucla/work/ntof_pass2/holistic9/reflife/red.npy',o); print(len(o),o['t'].max(),(o['s']==0).sum())
