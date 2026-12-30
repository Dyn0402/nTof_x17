"""roompose.py -- the room runs have another capsule, pose and beam than captrk's sample: ray trace of both -> roompose.csv"""
import numpy as np,pandas as pd,beam as B; h=[B.f[k] for k in B.f.keys() if 'TH2' in B.f.classname_of(k)][20]; u,v=B.rays(h,200000); s=10 if abs(h.axis(0).edges()).max()<30 else 1; u=u*s; v=v*s; u-=u.mean(); v-=v.mean(); O=[]
PC=(-15.2,-35,-8.1,-.02,.111); PR=(-12.2,-35,-5.7,-.082,.097); ra,rg=B.ra.copy(),B.rg.copy()
for nm,P,b,k in (('captrk: published, (10.9,7.0)',PC,(-4.3,-1.1),1),('room pose and beam, published capsule',PR,(-2.2,-1.2),1),('room pose and beam, drawn capsule (the room runs)',PR,(-2.2,-1.2),0),('captrk pose, drawn capsule',PC,(-4.3,-1.1),0)):
    B.ra=ra if k else ra*10.6/11.3; B.rg=rg if k else rg/1.08; m=[B.path(u[i::4]+b[0],v[i::4]+b[1],P,0,6)[0] for i in range(4)]; O.append((nm,np.mean(m),np.std(m)/2))
O=pd.DataFrame(O,columns='case mm e'.split()); O['rel']=O.mm/O.mm[0]; O.to_csv('roompose.csv',index=False); print(O.round(3).to_string())
