"""hardend.py -- does the upper end move like the 2.2 MeV line? Each bar, 4.5-9 MeV, stretch against the same bar at 7-12 ms, free normalisation"""
from dm import *; TB=[1.0079,2,4,7,12,19.95]
for p,r in RUN.items():
    z=np.load(f'r_{r}.npz'); o=np.full((8,5),np.nan)
    for i,b in enumerate(BARS):
        k=G[p,b]*P.k[b]; c=P.c[b]*G[p,b]; H=z['H_'+b]; I=[H[np.searchsorted(TE,u):np.searchsorted(TE,v)].sum(0) for u,v in zip(TB[:-1],TB[1:])]; ed=mv(np.linspace(4.5,9,16),k,c); R=np.r_[0,np.cumsum(I[3])]
        for t in(0,1,2,4):
            d=np.diff(np.interp(ed,AE,np.r_[0,np.cumsum(I[t])])); L=[]
            for g in np.linspace(.85,1.15,121):
                m=np.diff(np.interp(ed/g,AE,R)); n=d.sum()/m.sum(); L.append((((d-n*m)**2/(d+n*n*m+1)).sum(),g))
            o[i,t]=min(L)[1]
    print(p,'mean',np.nanmean(o,0).round(3),'+-',(np.nanstd(o,0,ddof=1)/8**.5).round(3))
