from lib import *; from a5 import simp,X,st,T; import a5
s=pd.read_parquet('cache/singles_beam.parquet'); e=[0,5,10,20,40,80,400]
for a in 'AC':
    q=s[(s.arm==a)&(s.ms>=25)]; x=X[(X.arm==a)&(X.dist<10)&(X.file=='lone')]; u=199.4-x.p0x; dc=(u-x.tx*239.6-16.1)/np.sqrt(1+x.tx**2); print(a,'data single dca',(np.histogram(q.dca_source_mm,e)[0]/len(q)).round(3),'sim lone',(np.histogram(abs(dc),e)[0]/len(dc)).round(3),'signed med',round(dc.median(),2)); 
    p=X[(X.arm==a)&(X.dist<10)&(X.file=='pair')]; g=p[p.prim]; u=199.4-g.p0x; dc=(u-g.tx*239.6-16.1)/np.sqrt(1+g.tx**2); print('  sim primary in pair events',(np.histogram(abs(dc),e)[0]/len(dc)).round(3))
