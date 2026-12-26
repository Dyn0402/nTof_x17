"""bipo.py -- delayed coincidences 214Bi-214Po (mean life 235.8 us) in one counter, beam-off runs >= 224608. Per counter and second-pulse amplitude band: gaps 30-3000 us after EVERY first pulse >= 20 mV (all pairs, not only neighbours: flat accidentals) -> bipo.csv"""
import numpy as np,glob,pandas as pd
ge=np.r_[30,60,100,160,240,340,480,680,1000,1500,2200,3000]*1e3; H={}; Tl=0
for f in sorted(glob.glob('red/lt_*.npz')):
    r=int(f[-10:-4])
    if r<224608 or r in(224622,224627,224651,224658,224706): continue
    z=np.load(f)
    if len(z['ZB'])<len(z['bn']): continue
    Z=z['ZP']; Tl+=len(z['bn'])*.08
    for d in range(4,12):
        for c in range(1,3 if d<8 else 9):
            q=(Z['det']==d)&(Z['ch']==c)&(Z['a']>=10); 
            if q.sum()<100: continue
            k=Z['b'][q]*1e9+Z['t'][q]; a=Z['a'][q]; o=np.argsort(k); k=k[o]; a=a[o]
            for A2 in((10,20),(20,40),(40,80),(80,160)):
                s=(a>=A2[0])&(a<A2[1]); ks=k[s]; f1=k[a>=20]; H.setdefault((d,c,A2),np.zeros(11)); H[(d,c,A2)]+=np.array([ (np.searchsorted(ks,f1+ge[i+1])-np.searchsorted(ks,f1+ge[i])).sum() for i in range(11)])
rows=[]; w=np.diff(ge)/1e3; g=np.exp(-ge[:-1]/235.8e3)-np.exp(-ge[1:]/235.8e3)
for k,h in H.items():
    # window edge: pairs lost ~ gap/80 ms, corrected
    ac=(1-(ge[1:]+ge[:-1])/2/8e7); X=np.stack([w*ac,g],1); m=np.maximum(h,1)
    for _ in range(10): C=np.linalg.inv((X/m[:,None]).T@X); b=C@((X/m[:,None]).T@h); m=np.maximum(X@b,1)
    rows.append(dict(det='PSS'+'ABCD'[k[0]-4] if k[0]<8 else 'LIQ'+'ABCD'[k[0]-8],ch=k[1],a2=f'{k[2][0]}-{k[2][1]}',pairs=h.sum(),bipo=b[1],e=C[1,1]**.5,chi2=((h-m)**2/m).sum(),ndf=9))
R=pd.DataFrame(rows); R['sig']=R.bipo/R.e; R.to_csv('bipo.csv',index=False); print('live',Tl); print(R.round(1).to_string())
