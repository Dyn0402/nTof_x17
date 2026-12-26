"""mapsplit.py -- is the central dip of lmap.py light or simulation? Per bar and |distance from the bar centre in u|: median amplitude above the cut in the data, and of the simulation alone (each over its bar median); same for v; for pointing blurs of 10, 27, 45 mm in the simulation. Even runs."""
import lmap as L; from lmap import *
O=[]
for a in ARM:
    t=T[(T.arm==a)&(T.run%2==0)]; u,v,_=cross(t,a); q=sm[sm[:,1]==inv_s[ARM.index(a)]]; rng=np.random.default_rng(3); Q=np.tile(q,(6,1)); ps=np.stack([S.smear_mV(Q[:,i],f'{a}{k+1}',rng) for k,i in enumerate((3,10))],1); ws=np.stack([S.smear_wall_mV(Q[:,i],f'{a}{k+1}',rng) for k,i in enumerate((17,20,23,26))],1); wo=(ws>[S.edge(f'W{a}{g}') for g in(1,2,3,4)]).any(1)
    for b in(0,1):
        n=f'{a}{b+1}'; e=[S.edge(f'{a}1'),S.edge(f'{a}2')]; cut=1.12*e[b]; i=(3,10)[b]; amp=t[f'p{b+1}'].to_numpy(); kd=(amp>cut)&(amp/e[b]>t[f'p{2-b}'].to_numpy()/e[1-b]); ko=wo&(ps[:,b]/e[b]>ps[:,1-b]/e[1-b])&(ps[:,b]>cut); uc=-101.6 if b==0 else 101.6; sg=-1 if b==0 else 1
        md,ms=np.median(amp[kd]),np.median(ps[ko,b])
        for lab,lo,hi in(('gap',-100,-60),('mid-in',-60,-26),('centre',-26,26),('mid-out',26,60),('outer',60,100)):
            f=lambda x,y:((sg*(x-uc)>lo)&(sg*(x-uc)<hi)&(abs(y)<100)); o=dict(bar=n,reg=lab,data=np.median(amp[kd&f(u,v)])/md)
            for bl in(0,27,45): su=Q[:,i+3]/np.maximum(Q[:,i],1e-3)+rng.normal(size=len(Q))*bl; sv=Q[:,i+4]/np.maximum(Q[:,i],1e-3)+rng.normal(size=len(Q))*bl; k=ko&f(su,sv); o[f'sim{bl}']=np.median(ps[k,b])/ms; o['nsim']=k.sum()
            O.append(o)
O=pd.DataFrame(O); O.to_csv(H+'mapsplit.csv',index=False)
for c in('data','sim0','sim27','sim45'): print(c); print(O.pivot(index='bar',columns='reg',values=c)[['outer','mid-out','centre','mid-in','gap']].round(3).to_string())
