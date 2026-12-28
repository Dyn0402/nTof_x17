"""trk.py -- G4 room, 1-20 ms: P by energy; by place; tracked share of the pairs"""
import numpy as np,pandas as pd
d=pd.read_parquet('wall/clu2.parquet'); d['r']=np.sqrt(d.x**2+d.y**2+d.z**2)/10; EB=(2,2.5,3,3.6,4.4,5.2,6.4,9)
for c in('he','w20','b4','jn','no','all'):
    q=d[(d.cfg==c)|(c=='all')]; print(c,'P by E',[(round(q.w[q.hit&(q.E>=a)&(q.E<b)].sum()/q.w[(q.E>=a)&(q.E<b)].sum(),3),int((q.hit&(q.E>=a)&(q.E<b)).sum())) for a,b in zip(EB[:-1],EB[1:])],'singles',[round(q.w[(q.E>=a)&(q.E<b)].sum(),1) for a,b in zip(EB[:-1],EB[1:])])
h=d[(d.E>=3)&(d.E<7)]; q=h[h.cfg.isin(['he','w20'])]; B=[0,8,15,25,40,60,100,1e4]
print('pairs with a chamber track, by arm DBAC',[round(q.w[q.hit&(q.arm==a)&(q.ntr>0)].sum()/q.w[q.hit&(q.arm==a)].sum(),2) for a in range(4)])
for a,b in zip(B[:-1],B[1:]): z=q[(q.r>=a)&(q.r<b)]; y=z[z.hit]; print(f'r {a}-{b} cm: share of hard {z.w.sum()/q.w.sum():.3f} P {y.w.sum()/z.w.sum():.3f} n {len(y)} tracked {y.w[y.ntr>0].sum()/max(y.w.sum(),1e-9):.2f}')
q=h[h.cfg.isin(['he','w20','no'])]; g=q.assign(wh=q.w*q.hit).groupby('Z').agg(w=('w','sum'),wh=('wh','sum'),n=('w','size')).sort_values('w',ascending=False).head(12); g['P']=g.wh/g.w; g['share']=g.w/g.w.sum(); print(g.round(3).to_string())
