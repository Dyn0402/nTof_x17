"""refsoft: own reduction of windows without protons. walls: ends within 60 ns, sum -> MeV; bars -> MeV. 0.1 MeV histograms per group/bar, in two halves of the window."""
import numpy as np,glob,sys
from ntof_calorimetry import scint_cal as sc
EB=np.round(np.arange(.2,9.01,.1),2); nE=len(EB)-1; EW=np.round(np.arange(.2,4.01,.1),2); nW=len(EW)-1
KW=sc.W.k; O={k:[] for k in('run','t','B','W','n','q','nW1','Bt')}; S=[]
for f in sorted(glob.glob('/media/ucla/work/ntof_pass2/holistic2/lifetime/red/lt_*.npz')):
    r=int(f[-10:-4])
    if r<224516: continue
    z=np.load(f); t=z['pk_psTime']/1e9; q=z['pk_PulseIntensity']/7e12; b=z['pk_BunchNumber']; g=t>1e6; S.append(np.c_[t[g],q[g],np.full(g.sum(),r),b[g]])
    P=z['ZP']; ZB=np.sort(z['ZB'])
    if P.dtype.names is None or not len(ZB): continue
    d=dict(zip(b,t)); dq=dict(zip(b,q)); N=len(ZB); i=np.searchsorted(ZB,P['b']); lv=(P['t']>2e5)&(P['t']<7.95e7)
    B=np.zeros((N,8,nE),'u1'); W=np.zeros((N,16,nW),'u1'); 
    try: per=sc.period_of(r)
    except ValueError: per='prod'
    for k in range(8):
        s=lv&(P['det']==4+k//2)&(P['ch']==k%2+1); e=sc.plastic_MeV(P['a'][s].astype(float),'ABCD'[k//2]+str(k%2+1),period=per)[0]; j=np.searchsorted(EB,e,'right')-1; o=(j>=0)&(j<nE); np.add.at(B[:,k],(i[s][o],j[o]),1)
    for k in range(16):
        L=[]
        for v in(1,2):
            s=lv&(P['det']==k//4)&(P['ch']==2*(k%4)+v); ky=i[s]*1e9+P['t'][s]; o=np.argsort(ky); L.append((ky[o],P['a'][s][o]))
        (ku,au),(kv,av)=L
        if len(ku)<2 or len(kv)<2: continue
        j=np.clip(np.searchsorted(kv,ku),1,len(kv)-1); j=np.where(abs(kv[j]-ku)<abs(kv[j-1]-ku),j,j-1); ok=abs(kv[j]-ku)<60; e=(au+av[j])[ok]/KW['ABCD'[k//4]+str(k%4+1)]; ii=(ku[ok]//1e9).astype(int); x=np.searchsorted(EW,e,'right')-1; o=(x>=0)&(x<nW); np.add.at(W[:,k],(ii[o],x[o]),1)
    O['run'].append(np.full(N,r)); O['t'].append([d.get(x,0.) for x in ZB]); O['q'].append([dq.get(x,-1.) for x in ZB]); O['B'].append(B); O['W'].append(W); O['n'].append(np.bincount(i,minlength=N)); print(r,per,N,flush=True)
O={k:np.concatenate(v) for k,v in O.items() if v}; S=np.concatenate(S); S=S[np.argsort(S[:,0])]; np.savez_compressed('w.npz',S=S,EB=EB,EW=EW,**O)
