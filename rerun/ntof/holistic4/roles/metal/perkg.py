"""perkg.py -- hard pulses (3-7 MeV, 1-20 ms, 8 bars, per 7e12 p) per kg of iron or copper, by distance of the part, from the existing room runs (ref3/room2/full_*.npz + inv_*.csv). -> perkg.csv"""
import numpy as np,pandas as pd,re; H='/media/ucla/work/ntof_pass2/holistic3/ref3/room2/'; R=[]
for per,s in(('none','npn'),('B4C','b4n'),('3He','nph')):
    x=dict(np.load(H+f'full_{s}.npz',allow_pickle=True)); 
    if per=='none': print({k:(v.shape,v.dtype) for k,v in x.items()}); print(x['names'][:20])
    t=x['t']/1e6; q=(x['e']>3)&(x['e']<7)&(t>1.0079)&(t<19.95); nm=x['names'].astype(str)[x['nm'][q]]; w=x['w'][q]; Z=x['Z'][q] if 'Z' in x else None
    I=pd.read_csv(f'inv_{per}.csv'); I['root']=I.id.str.replace(r'#.*$','',regex=True); I=I.groupby(['root','tag','mat']).agg(kg=('kg','sum'),d=('d_mean','mean'),dmin=('d_min','min')).reset_index()
    d=pd.DataFrame(dict(root=nm,w=w,Z=Z)); print(per,'total',w.sum(),'by Z',d.groupby('Z').w.sum().sort_values(ascending=False).head(12).round(1).to_dict())
    for z,mats in((26,('Fe','SS','steel','elec')),(29,('cable','elec','Cu'))):
        g=d[d.Z==z].groupby('root').w.agg(['sum',lambda v:(v**2).sum()]); g.columns=['hard','v']; m=I[I.mat.isin(mats)].copy(); fr={'Fe':.985,'steel':.985,'SS':.69,'elec':.27} if z==26 else {'cable':.44,'elec':.1,'Cu':1}; m['mz']=m.kg*m.mat.map(fr); m=m.merge(g,left_on='root',right_index=True,how='left').fillna(0.)
        for a,b in((0,700),(700,1000),(1000,1300),(1300,1700),(1700,2300),(2300,3200),(3200,4500)):
            k=m[(m.d>=a)&(m.d<b)&(m.mz>0)]
            if len(k): R.append(dict(per=per,Z=z,d0=a,d1=b,parts=len(k),kg=k.mz.sum(),hard=k.hard.sum(),e=k.v.sum()**.5,per_kg=k.hard.sum()/k.mz.sum(),e_kg=k.v.sum()**.5/k.mz.sum()))
R=pd.DataFrame(R); R.to_csv('perkg.csv',index=False); print(R.round(4).to_string())
