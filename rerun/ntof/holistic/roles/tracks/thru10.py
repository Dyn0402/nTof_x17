import numpy as np,pandas as pd
J=pd.read_parquet('cache/thru6.parquet'); print(len(J),J.cosmicA.mean(),J[['paA','paC','wA','wC','lA','lC']].describe().round(1).to_string()); nb=259344; live=52.86*3600
b=J[~J.cosmicA&(J.ms>=26)&(J.runA>=84)]; c=J[J.cosmicA&(J.runA>=84)]; f=nb*50e-3/live
print('beam',len(b),'cosmic expected',round(len(c)*f),'live scale',f)
for lo in (90,150,300,420):
    for fr in ('all','far'):
        s=lambda z:z if fr=='all' else z[z.far]
        B,C=s(b),s(c); both=lambda z:((z.paA>lo)&(z.paC>lo)).sum(); one=lambda z:((z.paA>lo)^(z.paC>lo)).sum(); x=both(B)-f*both(C); y=one(B)-f*one(C); print(lo,'mV',fr,'both %d one %d -> both/(both+one) %.3f +- %.3f; cosmic %.3f'%(x,y,x/(x+y),np.sqrt(both(B)+one(B))*.5/(x+y),both(C)/max(both(C)+one(C),1)))
mu=c; h=lambda z:np.nanpercentile(z,[16,50,84]).round(0); q=b[(b.paA>90)&(b.paC>90)]; print('both: min plastic',h(np.minimum(q.paA,q.paC)),'max',h(np.maximum(q.paA,q.paC)),' sum',h(q.paA+q.paC)); q=c[(c.paA>90)&(c.paC>90)]; print('cosmic both: min',h(np.minimum(q.paA,q.paC)),'max',h(np.maximum(q.paA,q.paC)))
