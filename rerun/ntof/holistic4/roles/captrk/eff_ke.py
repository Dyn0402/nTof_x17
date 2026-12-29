"""eff_ke.py -- captures / 12B efficiency at equal separation (s > 24 mm), and at equal separation and energy of the second electron -> eff_ke.csv"""
import pandas as pd,numpy as np; e=pd.read_parquet('dig/events.parquet'); p=e[(e.kind=='pair')&(e.s>=24)]; rng=np.random.default_rng(3); O=[]
for a in 'AC':
    q=p[p.arm==a]; sb=np.digitize(q.s,[40,80,120]); kb=np.digitize(q.ke2,[.3,.5,.8,1.2,1.8,2.5])
    for nm,c in (('separation',sb),('separation and energy',sb*7+kb)):
        c=pd.Series(c,index=q.index); b=q[q.src=='12B']; d=q[q.src!='12B']; bc,dc=c[b.index].to_numpy(),c[d.index].to_numpy(); y=b.y.to_numpy(); g=d.key0.to_numpy(); u,gi=np.unique(g,return_inverse=True); dy=d.y.to_numpy()
        def r(wb,wd):
            n=np.bincount(bc,wb,28); m=np.where(n>=8,np.bincount(bc,wb*y,28)/np.maximum(n,1),np.nan)[dc]; k=np.isfinite(m); return (wd*dy)[k].sum()/(wd*m)[k].sum()
        x=r(np.ones(len(y)),np.ones(len(dy))); B=[r(rng.poisson(1,len(y)).astype(float),rng.poisson(1,len(u))[gi].astype(float)) for _ in range(400)]; O.append(dict(arm=a,at_equal=nm,ratio=x,err=np.std(B)))
O=pd.DataFrame(O); O.to_csv('eff_ke.csv',index=False); print(O.round(3).to_string())
for n,z in O.groupby('at_equal'): w=1/z.err**2; print(n,'A+C %.3f +- %.3f'%((z.ratio*w).sum()/w.sum(),w.sum()**-.5))
