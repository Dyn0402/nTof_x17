"""mu_look.py -- beam-off: rates per tree and threshold, delayed pairs same channel -> mu_pairs.npz"""
import numpy as np,glob,sys
O=[];W=0;R=np.zeros((12,8))
for f in sorted(glob.glob('red/lt_*.npz')):
    z=np.load(f); 
    if len(z['ZB'])<len(z['bn']) or f[-10:-4] in('224622','224627','224651','224658','224706') or int(f[-10:-4])<224608: continue
    Z=z['ZP']; W+=len(z['bn']); print(f,len(z['bn']),flush=True)
    for d in range(4,12):
        for c in range(1,9):
            q=(Z['det']==d)&(Z['ch']==c); 
            if not q.any(): continue
            k=Z['b'][q]*1e9+Z['t'][q]; a=Z['a'][q]; t=Z['t'][q]; o=np.argsort(k); k,a,t=k[o],a[o],t[o]
            for i,h in enumerate((10,20,50,100,150,200,300,500)): R[d,i]+=(a>=h).sum()
            k=k[a>=15]; t=t[a>=15]; a=a[a>=15]
            for n in range(1,6):
                g=k[n:]-k[:-n]; ok=(g>30)&(g<50000); O.append(np.stack([np.full(ok.sum(),d),np.full(ok.sum(),c),g[ok],a[:-n][ok],a[n:][ok],t[:-n][ok]],1))
O=np.concatenate(O).astype('f4'); np.savez('mu_pairs.npz',P=O,W=W); print('windows',W,'live',W*.08,'s'); print((R/W/.08).round(1))
