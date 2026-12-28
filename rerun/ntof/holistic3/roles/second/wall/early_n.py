"""early_n.py -- data 3He production, early: singles and pairs per pulse in energy bins after 12B removal (late 45-78 ms scaled), for unfolding; also by arm; also ngrp -> wall/edata.csv"""
import numpy as np,pandas as pd
EB=np.array([2,2.5,3,3.6,4.4,5.2,6.4,7.2,8,10.]); T=29.14; ex=lambda a,b:np.exp(-a/T)-np.exp(-b/T); d=pd.read_parquet('wall/wds.parquet',columns=['arm','t','E','Eo','hit','acc']); d=d[(d.E>0)&(d.E>=d.Eo)]; Q=sum(pd.read_csv(f'wall/wd_b{i}.csv').ppp.sum() for i in(0,1)); O=[]
L=d[d.t>=45]; h=lambda q,w=None:np.histogram(q.E,EB,weights=w)[0]
for a,b in((1.2,2),(2,4),(4,8),(1.2,8),(8,20)):
    f=ex(a,b)/ex(45,78)
    for arm in(0,1,2,3,-1):
        q=d[(d.t>=a)&(d.t<b)]; l=L
        if arm>=0: q=q[q.arm==arm]; l=l[l.arm==arm]
        n,p=h(q),h(q,q.hit-q.acc); nl,pl=h(l),h(l,l.hit-l.acc); S,P=(n-f*nl)/Q,(p-f*pl)/Q; O+=[dict(t0=a,t1=b,arm=arm,E0=EB[i],E1=EB[i+1],s=S[i],es=n[i]**.5/Q,p=P[i],ep=(p[i]+f*f*pl[i])**.5/Q,b12=f*pl[i]/Q,late_s=nl[i],late_p=pl[i]) for i in range(len(EB)-1)]
O=pd.DataFrame(O); O.to_csv('wall/edata.csv',index=False); z=O[(O.arm<0)&O.t0.isin([1.2,2,4,8])]; z=z.assign(P=z.p/z.s); print(z[(z.t0!=1.2)|(z.t1==8)].round(4).to_string())
