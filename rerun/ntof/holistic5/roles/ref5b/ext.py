"""ext.py -- own reduction of the windows without protons: raw mV per bar -> E (tube response); source list with recorded and missing pulses -> ext.npz"""
import numpy as np,glob
from ntof_calorimetry import scint_cal as sc
EB=np.r_[np.arange(.5,3.01,.1),3.5,4,4.5,5,6,7,9]; A=[];S=[];log=[]
for f in sorted(glob.glob('/media/ucla/work/ntof_pass2/holistic2/lifetime/red/lt_*.npz')):
    r=int(f[-10:-4])
    if r<224516: continue
    z=np.load(f); t=z['pk_psTime']/1e9; q=z['pk_PulseIntensity']/7e12; b=z['pk_BunchNumber']; g=t>1e6; bn=z['bn']; ZB=z['ZB']
    S.append(np.c_[t[g],q[g],np.full(g.sum(),r)]); ds=np.diff(np.sort(t[g])) if g.sum()>1 else np.array([0.])
    Z=z['ZP']
    if Z.dtype.names is None: log.append((r,'empty',len(bn),len(ZB))); continue
    P=Z[(Z['det']>=4)&(Z['det']<8)]; per=sc.period_of(r) if r not in() else 'prod'
    H=np.zeros((len(ZB),8,len(EB)-1),'i2'); raw=[]
    for k in range(8):
        s=(P['det']==4+k//2)&(P['ch']==k%2+1)&(P['t']>2e5)&(P['t']<7.95e7); e=sc.plastic_MeV(P['a'][s].astype(float),'ABCD'[k//2]+str(k%2+1),run=r); e=e[0] if isinstance(e,tuple) else e
        i=np.searchsorted(ZB,P['b'][s]); j=np.searchsorted(EB,e,'right')-1; o=(j>=0)&(j<len(EB)-1); np.add.at(H[:,k],(i[o],j[o]),1); raw.append(P['a'][s].min() if s.any() else -1)
    d=dict(zip(b,t)); tt=np.array([d.get(x,0.) for x in ZB]); first=t[g].min() if g.any() else 0
    T=P['t']; same=0
    if len(ZB): A.append((np.full(len(ZB),r),tt,np.full(len(ZB),first),H,np.full(len(ZB),(q>.1).any())))
    log.append((r,per,len(bn),len(ZB),(q[g]>.1).sum(),np.diff(bn).max() if len(bn)>1 else 0,ds.max(),(ds>60).sum(),q[g].sum(),np.min([x for x in raw if x>=0]) if max(raw)>=0 else -1, P['t'].max()/1e6 if len(P) else 0))
S=np.concatenate(S); S=S[np.argsort(S[:,0])]; np.savez('ext.npz',run=np.concatenate([a[0] for a in A]),t=np.concatenate([a[1] for a in A]),first=np.concatenate([a[2] for a in A]),H=np.concatenate([a[3] for a in A]),on=np.concatenate([a[4] for a in A]),S=S,EB=EB)
for l in log: print(*[round(x,2) if isinstance(x,float) else x for x in l])
