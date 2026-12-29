"""d28.py -- own extraction of the 28Al activity in the plastics from windows without protons (lt_<run>.npz pulse lists), tube response with period, all beam pulses as source. -> d28.npz"""
import numpy as np,glob,sys
sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17'); from ntof_calorimetry import scint_cal as sc
D='/media/ucla/work/ntof_pass2/holistic2/lifetime/red/'; EB=np.arange(.6,5.01,.1); BARS=[a+b for a in'ABCD' for b in'12']
BAD=(224622,224627,224651,224658,224706); W=[];Q=[]
for f in sorted(glob.glob(D+'lt_*.npz')):
    r=int(f[-10:-4]); 
    if r<224540: continue
    z=np.load(f); pt=z['pk_psTime']/1e9; g=pt>1e6; I=z['pk_PulseIntensity']; k=g&(I>3e11); Q.append(np.c_[pt[k],I[k]/7e12])
    if r in BAD or 224587<r<224597: continue
    ZB=z['ZB']; Z=z['ZP']; 
    if not len(ZB): continue
    m=dict(zip(z['pk_BunchNumber'],pt)); H=np.zeros((len(ZB),8,len(EB)-1),'i2'); i=np.searchsorted(ZB,Z['b'])
    for b,bn in enumerate(BARS):
        s=(Z['det']==4+b//2)&(Z['ch']==b%2+1)&(Z['a']>8)&(Z['t']<7.99e7)&(Z['t']>1e5); e=sc.plastic_MeV(Z['a'][s].astype(float),bn,run=r); e=e[0] if isinstance(e,tuple) else e; j=np.digitize(e,EB)-1; o=(j>=0)&(j<len(EB)-1); np.add.at(H[:,b],(i[s][o],j[o]),1)
    t=np.array([m.get(b,0) for b in ZB]); W.append((np.full(len(ZB),r),t,H,np.full(len(ZB),k.any())))
Q=np.concatenate(Q); Q=Q[np.argsort(Q[:,0])]; np.savez('d28.npz',run=np.concatenate([w[0] for w in W]),t=np.concatenate([w[1] for w in W]),H=np.concatenate([w[2] for w in W]),on=np.concatenate([w[3] for w in W]),Q=Q,EB=EB); print(len(Q))
