"""h1.py -- own extraction of wall pulses in windows without protons, height from the track-calibrated table (wallcal/wall_bars.csv), not from the median of the background -> my.npz"""
import numpy as np,glob,pandas as pd
from multiprocessing import Pool
from ntof_calorimetry import scint_cal as sc
wb=pd.read_csv('../wallcal/wall_bars.csv'); w=wb.n_eff.to_numpy()
G={}
for (a,g),d in wb.groupby(['arm','grp']):
    G['ABCD'.index(a)*4+int(g)]=(d.lr0.mean(),d.lr_slope.mean(),d.lr0.std())     # bars equally weighted
def one(f):
    r=int(f[-10:-4]); z=np.load(f); P=z['ZP']; ZB=np.sort(z['ZB'])
    if P.dtype.names is None or not len(ZB): return r,len(ZB),np.zeros((0,5),'f4')
    P=P[(P['t']>2e5)&(P['t']<7.95e7)&(P['det']<4)]; i=np.searchsorted(ZB,P['b']); O=[]
    for k in range(16):
        S=[]
        for v in (1,2):
            s=(P['det']==k//4)&(P['ch']==2*(k%4)+v); T=i[s]*1e9+P['t'][s]; o=np.argsort(T); S.append((T[o],P['a'][s][o].astype(float)))
        (t1,a1),(t2,a2)=S; q=0
        if not len(t1) or not len(t2): continue
        # greedy mutual nearest neighbours
        n2=np.array([np.argmin(abs(t2[max(j-1,0):j+1]-x))+max(j-1,0) for j,x in zip(np.searchsorted(t2,t1),t1)]); n1=np.array([np.argmin(abs(t1[max(j-1,0):j+1]-x))+max(j-1,0) for j,x in zip(np.searchsorted(t1,t2),t2)])
        m=(n1[n2]==np.arange(len(t1)))&(abs(t2[n2]-t1)<50); e=(a1[m]+a2[n2[m]])/sc.W.k['ABCD'[k//4]+str(k%4+1)]; lr=np.log(a1[m]/a2[n2[m]]); y=(lr-G[k][0])/G[k][1]; c=e>.2
        O.append(np.c_[t1[m][c]//1e9,np.full(c.sum(),k),e[c],y[c],lr[c]])
    return r,len(ZB),np.concatenate(O).astype('f4') if O else np.zeros((0,5),'f4')
if __name__=='__main__':
    for k,v in G.items(): print(k,np.round(v,4))
    F=[f for f in sorted(glob.glob('/media/ucla/work/ntof_pass2/holistic2/lifetime/red/lt_*.npz')) if int(f[-10:-4])>=224516]
    with Pool(5) as p: R=p.map(one,F,chunksize=1)
    off=0; A=[]; rr=[]
    for r,n,x in R:
        if n==0: continue
        x=x.astype('f8'); x[:,0]+=off; off+=n; A.append(x); rr+= [r]*n
    np.savez_compressed('my.npz',P=np.concatenate(A),run=np.array(rr)); print(off,sum(map(len,A)))
