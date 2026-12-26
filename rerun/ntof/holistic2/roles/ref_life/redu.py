"""redu.py -- own reduction of lifetime's ev/<run>.npz: H[run,bar8,E,t,class,ctl], per-run charge, per-window charge and earlier-pulse index, window length checks, beam-off and no-proton spectra. -> ref.npz, windows.parquet, zero.parquet"""
import numpy as np,glob,pandas as pd,sys
from concurrent.futures import ProcessPoolExecutor as PE
S='/media/dylan/data/x17/holistic2/lifetime/ev/'; O='/media/dylan/data/x17/holistic2/ref_life/'
EB=np.round(np.r_[np.arange(1.5,8.49,.2),np.arange(8.5,20.01,.5),25,30,60],3); TB=np.arange(4,80.01,1.)
def idx(t,pt,pq,tau,dtmin):
    o=np.argsort(pt); pt,pq=pt[o],pq[o]; r=np.zeros(len(t))
    # recursive sum
    A=np.zeros(len(pt)); a=0; last=pt[0] if len(pt) else 0
    for i in range(len(pt)): a=a*np.exp(-(pt[i]-last)/tau)+pq[i]; last=pt[i]; A[i]=a
    j=np.searchsorted(pt,t-dtmin)-1; ok=j>=0; r[ok]=A[j[ok]]*np.exp(-(t[ok]-pt[j[ok]])/tau); return r
def one(f):
    r=int(f[-10:-4]); z=np.load(f); bn=z['bn']; q=z['q']/7e12; o=dict(run=r)
    if len(bn)==0: return None
    m=dict(zip(z['pkb'],z['pkt']/1e9)); t=np.array([m.get(b,0.) for b in bn]); pt=z['pkt']/1e9; g=(pt>1e6)&(z['pkq']>3e11)
    W=pd.DataFrame(dict(run=r,b=bn,q=q,ps=t))
    if g.any():
        for n,ta in(('i8',1.210),('i16',10.286),('i28',194.3)): W[n]=idx(t,pt[g],z['pkq'][g]/7e12,ta,.3)
    for c in range(8): W[f'LC{c}']=z['LC'][:,c]
    H=None
    if 'T' in z.files:
        T=z['T']; w=np.searchsorted(bn,T['b']); bm=q>.1; k=(T['ctl']==0)
        W['tmax']=0.; mx=np.zeros(len(bn)); np.maximum.at(mx,w[k],T['t'][k]); W['tmax']=mx
        W['nL']=np.bincount(w[k&(T['E']>=3.3)&(T['E']<7.5)&(T['t']>20)&(T['t']<79)],minlength=len(bn))
        W['nL2']=np.bincount(w[k&(T['E']>=3.3)&(T['E']<7.5)&(T['t']>70)&(T['t']<79)],minlength=len(bn))
        k=bm[w]; T=T[k]; c=(q[w[k]]>.86).astype(int); i=T['a'].astype(int)*2+T['bar']
        H=np.histogramdd(np.stack([i,T['E'],T['t'],c,T['ctl']],1),[np.arange(9)-.5,EB,TB,[-.5,.5,1.5],[-.5,.5,1.5]])[0].astype('f4')
    Z=None
    if 'Z' in z.files: 
        y=z['Z']; Z=pd.DataFrame(dict(run=r,b=y['b'],t=y['t'],i=y['a'].astype(int)*2+y['bar'],E=y['E'],W=y['W']))
    return r,H,W,Z,bool((q>.1).any())
if __name__=='__main__':
    with PE(2) as p: R=[x for x in p.map(one,sorted(glob.glob(S+'2*.npz'))) if x]
    b=[x for x in R if x[1] is not None]; np.savez_compressed(O+'ref.npz',H=np.array([x[1] for x in b]),run=[x[0] for x in b],EB=EB,TB=TB)
    W=pd.concat([x[2].assign(beam=x[4]) for x in R]); W.to_parquet(O+'windows.parquet'); pd.concat([x[3].assign(beam=x[4]) for x in R if x[3] is not None]).to_parquet(O+'zero.parquet'); print(len(b),len(W))
