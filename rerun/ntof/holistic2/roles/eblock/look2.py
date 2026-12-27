import numpy as np,sys
for feu in sys.argv[1:]:
    z=np.load(f'state/run_145_stat090_0000_260805_14H06_000_{feu}.npz'); w=z['w']/4.; ms=z['ms']; ok=z['ok']; b=np.unpackbits(z['blocked'],axis=1).astype(bool); lev=z['lev'].astype(float); print('FEU',feu)
    for c,s in (('ded',z['I']>=600),('par',z['I']<600)):
        for lo,hi in ((1,1.1),(1.1,1.3),(1.3,1.6),(1.6,2),(2,2.5),(2.5,3),(3,4),(4,5),(6,7),(9,10),(14,16),(40,70)):
            m=ok&s&(ms>=lo)&(ms<hi)
            if m.sum()<8: continue
            L=lev[m]; B=b[m]; r=w[m]
            print(f'{c} {lo:4}-{hi:4} n {m.sum():4d} work {1-B.mean():.3f}  level of blocked p10/50/90 {np.percentile(L[B],[10,50,90]) if B.any() else None} noise {np.median(r[B]) if B.any() else 0:.1f} | level of working {np.percentile(L[~B],[10,50,90])} noise {np.percentile(r[~B],[10,50,90])}')
