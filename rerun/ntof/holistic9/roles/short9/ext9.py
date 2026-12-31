"""ext9.py -- windows without protons, same rows as refsoft/w.npz: wall pulses with height estimate ln(top/bottom), and coincidences (50 ns). -> pul.npz (one line per wall pulse > .2 MeV: window, group 0-15, E, lr, bar MeV same arm, number and energy of other groups in the same / neighbour / opposite arm)"""
import numpy as np,glob
from ntof_calorimetry import scint_cal as sc
KW=sc.W.k; off=0; O=[]; OB=[]; W=60.
for f in sorted(glob.glob('/media/ucla/work/ntof_pass2/holistic2/lifetime/red/lt_*.npz')):
    r=int(f[-10:-4])
    if r<224516: continue
    z=np.load(f); P=z['ZP']; ZB=np.sort(z['ZB'])
    if P.dtype.names is None or not len(ZB): continue
    N=len(ZB); P=P[(P['t']>2e5)&(P['t']<7.95e7)]; i=np.searchsorted(ZB,P['b']); 
    try: per=sc.period_of(r)
    except ValueError: per='prod'
    X=[]
    for k in range(16):
        L=[]
        for v in(1,2): s=(P['det']==k//4)&(P['ch']==2*(k%4)+v); ky=i[s]*1e9+P['t'][s]; o=np.argsort(ky); L.append((ky[o],P['a'][s][o]))
        (ku,au),(kv,av)=L
        if len(ku)<2 or len(kv)<2: continue
        j=np.clip(np.searchsorted(kv,ku),1,len(kv)-1); j=np.where(abs(kv[j]-ku)<abs(kv[j-1]-ku),j,j-1); ok=abs(kv[j]-ku)<60; e=(au+av[j])[ok]/KW['ABCD'[k//4]+str(k%4+1)]; lr=np.log(au[ok]/av[j][ok])*(-1 if k//4==3 else 1); m=e>.2; X.append(np.c_[ku[ok][m],np.full(m.sum(),k),e[m],lr[m]])
    B=[]
    for k in range(8):
        s=(P['det']==4+k//2)&(P['ch']==k%2+1); e=sc.plastic_MeV(P['a'][s].astype(float),'ABCD'[k//2]+str(k%2+1),period=per)[0]; m=e>.3; B.append(np.c_[(i[s]*1e9+P['t'][s])[m],np.full(m.sum(),k),e[m]])
    X=np.concatenate(X); X=X[np.argsort(X[:,0])]; B=np.concatenate(B); B=B[np.argsort(B[:,0])]; n=len(X); arm=X[:,1]//4; bar=np.zeros(n); oth=np.zeros((n,4)); eo=np.zeros((n,4)); op=np.zeros(n)
    lo,hi=np.searchsorted(B[:,0],X[:,0]-W),np.searchsorted(B[:,0],X[:,0]+W)
    for q in np.flatnonzero(hi>lo):
        for m in range(lo[q],hi[q]):
            d=int(B[m,1]//2-arm[q])%4
            if d==0: bar[q]=max(bar[q],B[m,2])
            elif d==2: op[q]=max(op[q],B[m,2])
    for s in range(1,8):
        if s>=n: break
        c=np.flatnonzero(X[s:,0]-X[:-s,0]<W)
        for a,b in((c,c+s),(c+s,c)): d=((arm[b]-arm[a])%4).astype(int); np.add.at(oth,(a,d),1); np.maximum.at(eo,(a,d),X[b,2])
    O.append(np.c_[X[:,0]//1e9+off,X[:,1:],bar,op,oth,eo].astype('f4')); OB.append(np.c_[B[:,0]//1e9+off,B[:,1:]].astype('f4')); off+=N
np.savez_compressed('pul.npz',P=np.concatenate(O),B=np.concatenate(OB),n=off); print(off,sum(map(len,O)))
