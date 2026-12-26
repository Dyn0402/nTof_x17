"""redu2.py -- triggers by run, pulse type, earlier-pulse group (8Li index), arm, energy group, 1 ms : G[run,class,ib,arm,e,t] and per group sums nb,q,i8,q*i8,i16,q*i16 -> grp.npz"""
import numpy as np,pandas as pd,sys
from concurrent.futures import ProcessPoolExecutor as PE
O='/media/dylan/data/x17/holistic2/ref_life/'; S='/media/dylan/data/x17/holistic2/lifetime/ev/'
IB=np.array([-1,.02,.1,.2,.3,.45,9]); EG=np.array([2.5,3.3,4.5,7.5,8.5,13.]); TB=np.arange(8,80.)
W=pd.read_parquet(O+'windows.parquet'); W=W[W.beam&(W.q>.1)]
def one(r):
    w=W[W.run==r]; z=np.load(f'{S}{r}.npz'); T=z['T']; T=T[T['ctl']==0]; b=w.b.to_numpy(); o=np.argsort(b); j=np.searchsorted(b[o],T['b']); j=np.minimum(j,len(b)-1); ok=b[o][j]==T['b']; T=T[ok]; j=o[j[ok]]
    c=(w.q>.86).astype(int).to_numpy(); ib=np.clip(np.digitize(w.i8,IB)-1,0,5)
    G=np.histogramdd(np.stack([c[j],ib[j],T['a'],T['E'],T['t']],1),[np.arange(3)-.5,np.arange(7)-.5,np.arange(5)-.5,EG,TB])[0].astype('f4')
    s=np.zeros((2,6,8))
    for k,v in enumerate((np.ones(len(w)),w.q,w.i8,w.q*w.i8,w.i16,w.q*w.i16,w.i28,w.q**2)): np.add.at(s[:,:,k],(c,ib),np.asarray(v))
    return G,s
if __name__=='__main__':
    R=np.sort(W.run.unique()); X=[one(r) for r in R]; np.savez_compressed(O+'grp.npz',G=np.array([x[0] for x in X]),s=np.array([x[1] for x in X]),run=R,IB=IB,EG=EG,TB=TB)
    s=np.array([x[1] for x in X]).sum(0); print(s[:,:,0]); print((s[:,:,2]/s[:,:,0]).round(3)); print((s[:,:,1]/s[:,:,0]).round(4))
