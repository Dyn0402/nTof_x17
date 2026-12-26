"""yscale.py -- y scale of B below 300 V: correction CY(v) from the tuning half, checked on the test half"""
import numpy as np,pandas as pd; from v0 import fit
b=pd.read_parquet('cache/bc.parquet',columns=['ms','x_local','y_local','ty','v','wall_B','test'],filters=[('ms','>=',20),('wall_B','==',True)]); b=b[(b.x_local.abs()<130)&(b.y_local.abs()<130)]
e=[5,6,7,8,9,10,12,14,18,24,34]; g=[fit(q.y_local.to_numpy(float)/239.1,q.ty.to_numpy(float))[0]/.8165 for a,c in zip(e[:-1],e[1:]) for q in [b[~b.test&(b.v>=a)&(b.v<c)]]]; m=(np.array(e[:-1])+e[1:])/2; print(dict(zip(m,np.round(g,3)))); p=np.polyfit(1/m,g,1); print('CY factor = %.3f %+.2f/v'%(p[1],p[0]))
for a,c in zip(e[:-1],e[1:]): q=b[b.test&(b.v>=a)&(b.v<c)]; f=fit(q.y_local.to_numpy(float)/239.1,(q.ty/np.maximum(np.polyval(p,1/q.v),1)).to_numpy(float)); print(a,c,round(f[0]/.8165,3),'+-',round(f[3]/.8165,3))
