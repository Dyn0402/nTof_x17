import numpy as np
z=np.load('state/run_145_stat090_0000_260805_14H06_000_3.npz'); w=z['w']/4.; ms=z['ms']; ok=z['ok']; b=np.unpackbits(z['blocked'],axis=1).astype(bool); lev=z['lev']
print('ref',np.percentile(z['ref'],[1,10,50,90,99]),'thr',np.percentile(z['thr'],[1,50,99]),'never',z['never'].sum())
for lo,hi in ((1,2),(2,3),(5,6),(8,9),(30,70)):
    for c,s in (('ded',z['I']>=600),('par',z['I']<600)):
        m=ok&s&(ms>=lo)&(ms<hi); r=(w[m]/z['ref'])[:,~z['never']]; low=b[m]&~(w[m]<=z['thr'])
        print(lo,hi,c,m.sum(),'hist w/ref 0..2:',np.histogram(r,[0,.05,.1,.15,.2,.25,.3,.4,.5,.7,1,1.5,9])[0]/r.size.__float__().__round__(0) if 0 else np.round(np.histogram(r,[0,.05,.1,.15,.2,.25,.3,.4,.5,.7,1,1.5,1e3])[0]/r.size,3),'blocked',b[m].mean().round(3),'of which baseline',low.mean().round(3))
