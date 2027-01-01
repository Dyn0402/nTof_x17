"""lib10.py -- own coincidence count on run/p_<run>.npz"""
import numpy as np; OPP=[2,3,0,1]; ARM=lambda c:np.where(c<8,c//2,(c-8)//4); TH=lambda c:np.where(c<8,.5,.3); W=9.; SB=(70.,310.); F=2*W/(2*(SB[1]-SB[0])); CH=[a+str(i) for a in 'ABCD' for i in(1,2)]+[a+'g'+str(i) for a in 'ABCD' for i in(1,2,3,4)]
def load(r):
    z=np.load(f'run/p_{r}.npz'); return {k:z[k] for k in z}
def pairs(d,lo=3.,hi=7.,sel=None):
    """tags (index) and all pairs tag - pulse in another arm above threshold within +-320 ns: (tag index in T, pulse index, dt)"""
    K,C,E,t=d['K'],d['C'].astype(int),d['E'],d['T']; m=(C<8)&(E>lo)&(E<hi)
    if sel is not None: m&=sel(t)
    T=np.flatnonzero(m); ok=np.flatnonzero(E>TH(C)); k=K[ok]; a=np.searchsorted(k,K[T]-325); b=np.searchsorted(k,K[T]+325); n=b-a; i=np.repeat(np.arange(len(T)),n); j=ok[np.arange(n.sum())-np.repeat(np.cumsum(n)-n,n)+np.repeat(a,n)]; g=ARM(C[T[i]])!=ARM(C[j]); return T,i[g],j[g],K[j[g]]-K[T[i[g]]]
def offs(d,lo=3.,hi=7.,base=None):
    """time offset per (tag bar, partner channel), mode of the difference"""
    T,i,j,dt=pairs(d,lo,hi); C=d['C'].astype(int); o=np.zeros((8,24)); n=np.zeros((8,24))
    for a in range(8):
        for c in range(24):
            x=dt[(C[T[i]]==a)&(C[j]==c)&(np.abs(dt)<60)]
            if len(x)<15: o[a,c]=np.nan; continue
            h,e=np.histogram(x,np.arange(-60,61,2)); s=np.convolve(h,np.ones(5),'same'); c0=e[s.argmax()]+1; q=x[np.abs(x-c0)<10]; o[a,c]=np.median(q); n[a,c]=s.max()-np.median(s)
    return o,n
def kind(ct,cp): op=np.array(OPP)[ARM(ct)]==ARM(cp); return np.where(cp<8,0,2)+op       # 0 P nb, 1 P op, 2 W nb, 3 W op
KN=['P nb','P op','W nb','W op']
