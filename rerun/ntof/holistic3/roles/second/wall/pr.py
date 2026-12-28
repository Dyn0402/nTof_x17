"""pr.py <tags...> -- P(wall | plastic) from room-type cluster files; the arms are DBAC; largest bar"""
import sys,uproot,numpy as np,os
WM=np.array([40/125,37/122,29/85,40/120]); rng=np.random.default_rng(1); sm=lambda x:x*(1+.06*rng.standard_normal(x.shape)/np.sqrt(np.maximum(x,.05)))
for t in sys.argv[1:]:
    a=uproot.open(f'wall/sim/{t}_clu.root')['clu'].arrays(['g','p','arm','n','ntr'] if 0 else ['g','p','arm','ntr'],library='np'); N=int(open(f'wall/sim/{t}_n.txt').read()); p=sm(a['p']).max(1); g=sm(a['g']).max(1); h=g>WM[a['arm']]
    for lo,hi in((3,7),(2,2.5),(3,3.6),(3.6,4.4),(4.4,5.2),(5.2,6.4),(6.4,9)): k=(p>=lo)&(p<hi); n=k.sum(); m=(k&h).sum(); print(t,f'{lo}-{hi}: singles/1e6 {n/N*1e6:.0f} pairs {m/N*1e6:.1f} (n {m}, tracked {(a["ntr"][k&h]>0).mean() if m else 0:.2f}) P {m/max(n,1):.3f} +- {m**.5/max(n,1):.3f}', 'by arm',[round((k&h&(a['arm']==i)).sum()/max((k&(a['arm']==i)).sum(),1),3) for i in range(4)] if hi==7 else '')
