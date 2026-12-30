import pandas as pd,numpy as np
r=np.random.default_rng(66); b=pd.read_csv('/media/ucla/work/ntof_pass2/holistic2/geant/field/b12_out_geant2.csv'); b['k']=b.volume.str.split(':').str[0]; BD=(b.x_mm.abs()>=b.z_mm.abs())&(b.x_mm.abs()>200)
for k,h in (('plastic',150),('wall',250),('liquid',None),('lsvessel',None)):
    d=b[(b.k==k)&BD][['volume','x_mm','y_mm','z_mm']].copy(); n=len(d)
    if h: d['y_mm']=r.uniform(-h,h,n)
    else: w=np.exp(-.005*d.y_mm); d=d.iloc[r.choice(n,200000,p=w/w.sum())]
    d.to_csv(f'bd_{k}.csv',index=False); print(k,n)
d=b[(b.k=='chamber')][['volume','x_mm','y_mm','z_mm']]; d.to_csv('bd_chamber.csv',index=False); print('chamber',len(d))
