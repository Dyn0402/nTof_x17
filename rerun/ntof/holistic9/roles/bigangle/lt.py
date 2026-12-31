import pandas as pd,numpy as np
r=pd.read_parquet('rest3.parquet'); r['ho1']=r.h1; f=(r.doca>40)|(r.vax>100); h=np.arange(-150,151,25)
for nm,k in (('late >1.5',r.dl>1.5),('.5-1.5',r.dl.between(.5,1.5)),('prompt |dl|<.5',r.dl.abs()<.5),('early < -.5',r.dl<-.5)):
    z=r[f&k]; print(nm,len(z)); 
    for a,b in ((0,60),(60,120),(120,250),(250,1e9)): q=z[z.gx2.abs().between(a,b)&(z.gt2.abs()<15)]; print('   |gx2| %g-%g: height of line 1 at arm 2 minus track'%(a,b),np.histogram(q.gy2,h)[0])
    print('   line 1 offset from axis',np.histogram(z.c1,[-1e9,-100,-45,-20,20,45,100,1e9])[0],' height offset line1',np.histogram(z.h1,[-1e9,-100,-45,-20,20,45,100,1e9])[0],'line2 height off',np.histogram(z.h2,[-1e9,-100,-45,-20,20,45,100,1e9])[0])
