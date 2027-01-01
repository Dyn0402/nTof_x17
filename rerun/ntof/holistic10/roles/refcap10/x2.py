import pandas as pd,numpy as np
s=pd.read_parquet('../offcap10/simtracks.parquet'); k=s[s.t.between(3,16)&(s.arm>1)&s.off].copy(); k['D']=np.sqrt(k.sx**2+k.sy**2+k.sz**2); k['src']=np.where(k.set=='halo','edge',np.where(k.cap,'capsule',np.where(k.D<1300,'near','far')))
print(k.groupby(['src','arm']).wt.agg(['sum','size']),k.groupby('src').wt.sum(),(k.wt**2).groupby(k.src).sum()**.5)
r=pd.read_parquet('../offcap10/room_new.parquet'); r=r[(r.kind!=3)&r.ms.between(3,16)&r.off&(r.arm>1)]; r['wt']=r.w*r.trig; print(r.groupby('s').wt.sum())
